"""Regional spatial optimisation with the original sampling and exposure schedule."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from block_graph import BlockGraph
from sampling import probabilities, corrected_loss
from spatial_transformer import BlockFireModel, tensor_batch

# Share the atomic writers and weights-only reader with the activity trainer.
sys.path.append(str(Path(__file__).resolve().parents[1] / "07_activity_model"))
from checkpoint_manager import fingerprint, save_checkpoint, load_checkpoint, save_json, tensor_hash


SEED = 20261011
PASSES = 3
RECIPE = dict(architecture=BlockFireModel.name, width=192, heads=6, dropout=0.1,
              views=[3, 6, 12, 24], temporal_layers=4, within_block_layers=2,
              graph_layers=2, tile_width=16, positive_sampling=0.25, seed=SEED,
              optimizer="AdamW", betas=[0.9, 0.999], eps=1e-8, weight_decay=0.01,
              clip_norm=1.0, base_lr=3e-5, peak_lr=3e-4, warmup_passes=0.1,
              passes=PASSES, loss="sampling-corrected binary cross-entropy",
              loader_workers=2, prefetch=2)


def configure(device):
    """Keep production GPU arithmetic explicit. CPU mode is for small checks."""
    torch.set_num_threads(4)
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Production training needs CUDA with native BF16. Use --device cpu for tests.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(0.65)
    elif device != "cpu":
        raise ValueError("Device must be cuda or cpu")


def mixed_precision(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


def lr_at(p):
    """Linear warm-up during 0.1 pass followed by 2.9 passes of cosine decay."""
    if p < 0.1:
        return 3e-5 + 2.7e-4 * p / 0.1
    return 3e-5 + 2.7e-4 * 0.5 * (1 + math.cos(math.pi * min(1., (p - 0.1) / 2.9)))


def initialize(sizes, device):
    torch.manual_seed(SEED)
    if device == "cuda":
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = BlockFireModel(sizes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01,
                                  betas=(0.9, 0.999), eps=1e-8, foreach=False, fused=False)
    return model, optimizer


def array_hash(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def geography(data):
    # The production national grid is 9,000 cells wide. Tests also use smaller grids.
    width = (data.region.identity["grid"][1] + 3) // 4
    return BlockGraph(data.blocks, block_width=width)


class TrainingIndex:
    """One draw chooses a year uniformly, then a tile within that year."""

    def __init__(self, data):
        self.years, self.y, self.mask = data.training()
        self.graph = geography(data)
        shape = (len(self.years), self.graph.N)
        if (not self.years or self.y.shape != shape or self.mask.shape != shape
                or self.mask.dtype != bool or not np.isin(self.y[self.mask], [0, 1]).all()):
            raise ValueError("Invalid spatial labels or observation masks")
        self.counts = self.mask.sum(1)
        self.population = int(self.counts.sum())
        positives = self.mask & (self.y == 1)
        n = np.stack([self.mask[:, core].sum(1) for core in self.graph.cores], axis=1)
        p = np.stack([positives[:, core].sum(1) for core in self.graph.cores], axis=1)
        self.q = probabilities(n, p)
        self.receipt = dict(
            target_months=[int(y) * 100 + data.region.month for y in self.years],
            supervised_population=self.population, three_pass_threshold=PASSES * self.population,
            complete=self.counts.tolist(), positive=positives.sum(1).tolist(),
            incomplete_positive_excluded=((self.y == 1) & ~self.mask).sum(1).tolist(),
            labels_sha256=array_hash(self.y), loss_mask_sha256=array_hash(self.mask),
            sampler_sha256=array_hash(self.q), vocab_sizes=list(data.vocab_sizes),
        )


def _draws(index, data, sampler):
    """Only the state after a consumed draw may be checkpointed. Prefetch is speculative."""
    def load(t, j):
        core = index.graph.cores[j]
        context = index.graph.context(core)
        return context, data.batch(index.years[t], context["indices"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = deque()
        while True:
            while len(pending) < 2:
                t = int(sampler.integers(len(index.years)))
                j = int(sampler.choice(len(index.graph.cores), p=index.q[t]))
                pending.append((t, j, sampler.bit_generator.state, pool.submit(load, t, j)))
            t, j, state, future = pending.popleft()
            yield t, j, state, future.result()


def graph_tensors(context, device):
    return (torch.as_tensor(context["neighbours"], device=device),
            torch.as_tensor(context["edges"], device=device))


def update(model, opt, batch, context, y, mask, n, q, lr, device):
    features = tensor_batch(batch, device, pin_memory=device == "cuda")
    neighbours, edges = graph_tensors(context, device)
    labels = torch.as_tensor(y, device=device)
    selected = torch.as_tensor(mask, device=device)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    with mixed_precision(device):
        logits = model(features, neighbours, edges)[context["core_local"]]
    loss = corrected_loss(logits, labels, selected, n, q)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite spatial loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    per = F.binary_cross_entropy_with_logits(logits[selected].detach(), labels[selected].float(),
                                              reduction="none")
    pos = labels[selected] == 1
    return dict(lr=lr, loss=loss.item(), positive_loss=float(per[pos].sum() / (n * q)),
                negative_loss=float(per[~pos].sum() / (n * q)), gradient_norm=float(norm))


def _checkpoint(path, identity, model, opt, sampler_state, progress, device):
    state = dict(identity=identity, model=model.state_dict(), optimizer=opt.state_dict(),
                 sampler=json.dumps(sampler_state), cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                 progress=progress)
    save_checkpoint(path, state)


def _restore(path, identity, model, opt, sampler, device):
    state = load_checkpoint(path, identity)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sampler.bit_generator.state = json.loads(state["sampler"])
    torch.set_rng_state(state["cpu_rng"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["progress"]


def train(folder, data, index, identity, device):
    """Persist a resumable optimiser state and a small weights file at each pass."""
    sampler = np.random.default_rng(SEED)
    model, opt = initialize(data.vocab_sizes, device)
    resume = folder / "resume.pt"
    log = folder / "training.jsonl"
    if resume.exists():
        progress = _restore(resume, identity, model, opt, sampler, device)
    else:
        save_json(folder / "INITIALIZATION.json", dict(
            source="scratch", seed=SEED, parameters=sum(p.numel() for p in model.parameters()),
            vocab_sizes=list(data.vocab_sizes), sha256=tensor_hash(model)))
        progress = dict(steps=0, exposure=0, passes=0, clipped=0, log_bytes=0,
                        year_draws=[0] * len(index.years))
        _checkpoint(resume, identity, model, opt, sampler.bit_generator.state, progress, device)

    size = index.population
    committed = progress["log_bytes"]
    if committed and (not log.exists() or log.stat().st_size < committed):
        raise ValueError("Missing committed training history")
    model.train()
    last = time.monotonic()
    draws = _draws(index, data, sampler)
    try:
        with log.open("a+b") as out:
            # Remove any log tail from an update after the last complete checkpoint.
            out.truncate(committed)
            out.seek(committed)
            while progress["exposure"] < PASSES * size:
                t, j, state, (context, batch) = next(draws)
                core = index.graph.cores[j]
                mask = index.mask[t, core]
                y = index.y[t, core]
                q = float(index.q[t, j])
                stats = update(model, opt, batch, context, y, mask, int(index.counts[t]), q,
                               lr_at(progress["exposure"] / size), device)
                progress["steps"] += 1
                progress["exposure"] += int(mask.sum())
                progress["clipped"] += int(stats["gradient_norm"] > 1)
                progress["year_draws"][t] += 1
                exposure = progress["exposure"]
                row = dict(update=progress["steps"], target_month=index.receipt["target_months"][t],
                           tile=j, q=q, supervised=int(mask.sum()), positive=int((y[mask] == 1).sum()),
                           exposure=exposure, passes=exposure / size, **stats)
                out.write((json.dumps(row, allow_nan=False) + "\n").encode())
                milestone = exposure // size
                due = milestone > progress["passes"]
                if due:
                    progress["passes"] = milestone
                    name = f"pass_{milestone}.0.pt"
                    save_checkpoint(folder / name, dict(identity=identity, model=model.state_dict(),
                                                         pass_number=milestone))
                    print(f"  Pass {milestone}  {progress['steps']:,} updates  "
                          f"{exposure:,} supervised examples", flush=True)
                if due or time.monotonic() - last >= 300:
                    out.flush()
                    progress["log_bytes"] = out.tell()
                    _checkpoint(resume, identity, model, opt, state, progress, device)
                    last = time.monotonic()
    finally:
        draws.close()
    if progress["passes"] != PASSES or progress["exposure"] < PASSES * size:
        raise ValueError("Invalid final pass")
    return dict(population=size, actual_passes=progress["exposure"] / size,
                final_sha256=tensor_hash(model), **progress)

"""Reproduce the full-batch CPU activity and seasonal-reference fits."""

import math
import random

import numpy as np
from scipy.special import logit
import torch

from activity_transformer import ActivityModel
from beta_binomial import bb_logp
from checkpoint_manager import load_checkpoint, save_checkpoint, save_json, save_rows, tensor_hash
from seasonal_reference import Seasonal


SEED = 20261012
EPOCHS = 600
CHECKPOINT_INTERVAL = 25
CPU_THREADS = 2
RECIPE = dict(model=ActivityModel.name, windows=list(ActivityModel.windows), features=396,
              width=48, heads=4, layers=2, feedforward=192, dropout=0.15, activation="gelu",
              seed=SEED, epochs=EPOCHS, warmup_epochs=60, learning_rate=[0.0001, 0.001],
              decay="cosine", optimizer="AdamW", weight_decay=0.01, betas=[0.9, 0.999],
              eps=1e-8, gradient_clip=1.0, checkpoint_interval=CHECKPOINT_INTERVAL,
              cpu_threads=CPU_THREADS, full_batch=True, likelihood="beta-binomial float64")


def learning_rate(epoch):
    if not 1 <= epoch <= EPOCHS:
        raise ValueError("Epoch must be between 1 and 600")
    if epoch <= 60:
        return 1e-4 + 9e-4 * epoch / 60
    return 1e-4 + 9e-4 * 0.5 * (1 + math.cos(math.pi * (epoch - 60) / 540))


def initialize(counts, population, static_width):
    """Each fit covers only one target month. Unrepresented months get its mean bias."""
    if not len(counts) or population <= 0 or any(c < 0 or c > population for c in counts):
        raise ValueError("Expected eligible, bounded fire counts")
    bias = float(logit(np.clip(np.mean(counts, dtype=np.float64) / population, 1e-10, 1 - 1e-10)))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = ActivityModel(396, static_width, bias)
    reference = Seasonal([bias] * 12)
    return model, reference, bias


def _optimizer(module):
    return torch.optim.AdamW(module.parameters(), lr=0.001, weight_decay=0.01,
                             betas=(0.9, 0.999), eps=1e-8, foreach=False)


def train(directory, batch, identity):
    """Resume only at complete updates. Both optimisers and dropout state are restored."""
    torch.set_num_threads(CPU_THREADS)
    target = batch.labels
    x = torch.from_numpy(batch.x)
    calendar = torch.from_numpy(batch.calendar)
    target_index = torch.tensor([m % 100 - 1 for m in target.targets], dtype=torch.int64)
    static = torch.from_numpy(batch.static)
    observed = torch.tensor(target.counts, dtype=torch.float64)
    model, reference, bias = initialize(target.counts, target.N, static.numel())
    initial = dict(seed=SEED, source="scratch", sha256=tensor_hash(model),
                   target_derived_bias=bias, reference_bias=[bias] * 12,
                   consumed_months=target.targets, weights_reused=False)
    optim, baseline = _optimizer(model), _optimizer(reference)
    checkpoint = directory / "resume.pt"
    start, curve = 0, []
    if checkpoint.exists():
        saved = load_checkpoint(checkpoint, identity)
        start, curve = saved["epoch"], saved["curves"]
        if (type(start) is not int or not 1 <= start <= EPOCHS or start % CHECKPOINT_INTERVAL
                or [row["epoch"] for row in curve] != list(range(1, start + 1))):
            raise ValueError("Inconsistent activity checkpoint")
        model.load_state_dict(saved["model"], strict=True)
        reference.load_state_dict(saved["reference"], strict=True)
        optim.load_state_dict(saved["optimizer"])
        baseline.load_state_dict(saved["reference_optimizer"])
        torch.set_rng_state(saved["rng"])
        del saved

    save_json(directory / "INITIAL_TENSORS.json", initial)
    model.train()
    reference.train()
    for epoch in range(start + 1, EPOCHS + 1):
        rate = learning_rate(epoch)
        for op in (optim, baseline):
            for group in op.param_groups:
                group["lr"] = rate
            op.zero_grad(set_to_none=True)
        eta = model(x, calendar, target_index, static)
        loss = -bb_logp(observed, target.N, eta, model.kraw).mean()
        ref_loss = -bb_logp(observed, target.N, reference(target_index), reference.kraw).mean()
        if not torch.isfinite(loss + ref_loss):
            raise FloatingPointError(f"Nonfinite activity loss at epoch {epoch}")
        loss.backward()
        ref_loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        baseline.step()
        curve.append(dict(epoch=epoch, nll=loss.item(), reference_nll=ref_loss.item(),
                          lr=rate, gradient=norm.item()))
        if epoch % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(checkpoint, dict(identity=identity, epoch=epoch, curves=curve,
                            model=model.state_dict(), reference=reference.state_dict(),
                            optimizer=optim.state_dict(), reference_optimizer=baseline.state_dict(),
                            rng=torch.get_rng_state()))
            save_json(directory / "PROGRESS.json", curve[-1])
            if epoch % 100 == 0:
                print(f"  Epoch {epoch}/{EPOCHS}  training NLL {curve[-1]['nll']:.5f}", flush=True)

    if not all(torch.isfinite(p).all() for m in (model, reference) for p in m.parameters()):
        raise FloatingPointError("Nonfinite final activity parameters")
    save_rows(directory / "training_curve.csv", curve)
    save_checkpoint(directory / "activity.pt", dict(identity=identity, epoch=EPOCHS,
                    model=model.state_dict(), reference=reference.state_dict()))
    return dict(parameters=sum(p.numel() for p in model.parameters()), epochs=EPOCHS,
                model_sha256=tensor_hash(model), reference_sha256=tensor_hash(reference),
                final_training_nll=curve[-1]["nll"], reference_training_nll=curve[-1]["reference_nll"])

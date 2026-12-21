"""Freeze one raw occurrence logit for every geographical fragment in a region."""

import numpy as np
import torch

from spatial_inputs import digest, read_json
from spatial_training import (PASSES, fingerprint, geography, graph_tensors, load_checkpoint,
                              mixed_precision, save_json, tensor_hash)
from spatial_transformer import BlockFireModel, predict_with_flags, tensor_batch


FINAL = f"pass_{PASSES}.0.pt"
FLAGS = ("no_local_evidence", "no_local_dynamic_evidence", "any_input_evidence_within_two_hops")


def checked_record(folder, data, identity=None):
    record = read_json(folder / "FITTED.json")
    if (record.get("status") != "SPATIAL_MODEL_FITTED" or record["binding"] != data.binding
            or record["passes"] != PASSES or record["checkpoint"] != FINAL
            or record["weights_sha256"] != digest(folder / FINAL)
            or (identity is not None and record["identity"] != identity)):
        raise ValueError(f"Missing, changed or incompatible spatial fit for {data.region.folder}")
    return record


def _load(folder, record, device):
    state = load_checkpoint(folder / FINAL, record["identity"])
    if state["pass_number"] != PASSES:
        raise ValueError("Expected the final three-pass model")
    model = BlockFireModel(record["binding"]["vocab_sizes"])
    model.load_state_dict(state["model"], strict=True)
    if tensor_hash(model) != record["final_sha256"]:
        raise ValueError("Spatial model parameters changed after training")
    return model.to(device).eval()


def _partial(path, results, stop, key):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez(out, key=key, stop=stop, **results)
    temp.replace(path)


@torch.no_grad()
def forecast(folder, output, data, record, device):
    """Predict the central tiles only. No future observations or policies are used."""
    output.mkdir(parents=True, exist_ok=True)
    year = data.parent.year
    graph = geography(data)
    model = _load(folder, record, device)
    key = fingerprint([data.parent.source, record["weights_sha256"], device, data.binding])
    state = output / "inference_resume.npz"
    results = dict(raw_logits=np.full(graph.N, np.nan, dtype=np.float32),
                   **{flag: np.zeros(graph.N, dtype=bool) for flag in FLAGS})
    start = 0
    if state.exists():
        with np.load(state, allow_pickle=False) as z:
            start = int(z["stop"].item())
            if z["key"].item() != key or not 0 <= start <= len(graph.cores):
                raise ValueError("Incompatible partial spatial forecast")
            for name, target in results.items():
                a = z[name]
                if a.shape != target.shape or a.dtype != target.dtype:
                    raise ValueError("Malformed partial spatial forecast")
                target[:] = a
    for j in range(start, len(graph.cores)):
        core = graph.cores[j]
        context = graph.context(core)
        features = data.batch(year, context["indices"])
        b = tensor_batch(features, device, pin_memory=device == "cuda")
        neighbours, edges = graph_tensors(context, device)
        with mixed_precision(device):
            p = predict_with_flags(model, b, neighbours, edges)
        for name, a in results.items():
            field = "logits" if name == "raw_logits" else name
            a[core] = p[field][context["core_local"]].cpu().numpy()
        if not np.isfinite(results["raw_logits"][core]).all():
            raise FloatingPointError(f"Nonfinite spatial score in tile {j}")
        if (j + 1) % 50 == 0:
            _partial(state, results, j + 1, key)
    if not np.isfinite(results["raw_logits"]).all():
        raise ValueError("Incomplete spatial forecast")
    results["global_block_id"] = data.blocks
    hashes = {}
    for name, a in results.items():
        path = output / f"{name}.npy"
        np.save(path, a, allow_pickle=False)
        hashes[path.name] = digest(path)
    dates = data.windows[year]
    save_json(output / "RAW_FORECAST_FROZEN.json", dict(
        year=year, target_month=year * 100 + data.region.month, region=data.region.label,
        input_cutoff=dates[-1], source_months=dates, all_fragments=graph.N,
        weights_sha256=record["weights_sha256"], binding=data.binding, files=hashes,
        target_outcomes_accessed=False, policies_applied=False,
        counts={name: int(results[name].sum()) for name in FLAGS}))
    state.unlink(missing_ok=True)
    return digest(output / "RAW_FORECAST_FROZEN.json")

"""Replay completed weights and summarise both exact regional count distributions."""

import numpy as np
import torch
from scipy.stats import betabinom

from activity_transformer import ActivityModel
from beta_binomial import distribution
from checkpoint_manager import load_checkpoint, tensor_hash
from activity_inputs import digest, read_json
from seasonal_reference import Seasonal
from training_engine import CPU_THREADS, EPOCHS


def checked_record(folder, inputs, identity=None):
    record = read_json(folder / "FITTED.json")
    if (record["status"] != "ACTIVITY_MODEL_FITTED" or record["epochs"] != EPOCHS
            or record["binding"] != inputs.binding
            or (identity is not None and record["identity"] != identity)):
        raise ValueError("Fitted model and selected preprocessing, year or region do not match")
    if digest(folder / "activity.pt") != record["weights_sha256"]:
        raise ValueError("Activity weights changed since training")
    if not 0 < record["N"] <= inputs.region.size:
        raise ValueError("Invalid activity population")
    return record


@torch.no_grad()
def forecast(folder, inputs, record):
    """A forecast requires the 24 predictor months only. No target store is accessed."""
    torch.set_num_threads(CPU_THREADS)
    r = inputs.region
    year = inputs.parent.year
    x, cm, static = inputs.window(year)
    state = load_checkpoint(folder / "activity.pt", record["identity"])
    if state["epoch"] != EPOCHS:
        raise ValueError("Prediction needs a completed activity fit")
    model = ActivityModel(396, len(static), 0.0)
    reference = Seasonal([0.0] * 12)
    for net, name in ((model, "model"), (reference, "reference")):
        net.load_state_dict(state[name], strict=True)
        if tensor_hash(net) != record[name + "_sha256"]:
            raise ValueError(f"Changed {name} parameters")
        net.eval()
    idx = torch.tensor([r.month - 1])
    eta = model(torch.from_numpy(x[None]), torch.from_numpy(cm[None]), idx, torch.from_numpy(static))
    dates = inputs.parent.run.window(r.month, year)
    return dict(year=year, target_month=year * 100 + r.month, region_label=r.label,
                region_index=r.index, input_cutoff=dates[-1], source_months=dates,
                distribution=distribution(eta[0], model.kraw, record["N"]),
                seasonal_reference=distribution(reference(idx)[0], reference.kraw, record["N"]),
                support_sha256=r.identity["initial_sha256"],
                training_end=record["training_end"], last_observed_target=record["last_observed_target"],
                weights_sha256=record["weights_sha256"])


def summary_row(result):
    model = result["distribution"]
    return dict(target_month=result["target_month"], region_label=result["region_label"],
                region_index=result["region_index"], input_cutoff=result["input_cutoff"],
                N=model["N"], mean=model["mean"], median=model["median"],
                lower50=model["interval50"][0], upper50=model["interval50"][1],
                lower80=model["interval80"][0], upper80=model["interval80"][1],
                lower95=model["interval95"][0], upper95=model["interval95"][1],
                seasonal_mean=result["seasonal_reference"]["mean"])


def score_forecast(result, observed_count, support_sha256):
    """Score a known held-out count on exactly the same fixed population."""
    if result["support_sha256"] != support_sha256:
        raise ValueError("Observation coverage differs from the forecast")
    if type(observed_count) is not int or not 0 <= observed_count <= result["distribution"]["N"]:
        raise ValueError("Expected an observed count on the fixed support")
    scores = {}
    for key in ("distribution", "seasonal_reference"):
        d = result[key]
        nll = -float(betabinom.logpmf(observed_count, d["N"], d["a"], d["b"]))
        if not np.isfinite(nll):
            raise ValueError("Nonfinite held-out count score")
        scores[key] = dict(nll=nll, absolute_error=abs(observed_count - d["mean"]),
                           covered80=d["interval80"][0] <= observed_count <= d["interval80"][1])
    return scores

"""Resolve year-specific final decisions and verify the portable release files."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from selection import digest, read, registry

ROOT = Path(__file__).resolve().parent


def resolved(month, label, year):
    """Materialise the actual settings embedded in the inference rules."""
    rule = registry()[str(month)]["entries"][label]
    base = {
        k: rule[k]
        for k in ("activity_floor", "geographic_share", "multiplier")
        if k in rule
    }
    if "annual_multipliers" in rule:
        base["multiplier"] = rule["annual_multipliers"][str(year)]
    if month == 12:
        from december_policy import _plan

        result = {"rule_file": f"policies/december/{label}.json"}
        for stage in _plan(label)["stages"]:
            if "stop_at_most_by_year" in stage:
                result["stop_at_most"] = stage["stop_at_most_by_year"][str(year)]
    else:
        if month <= 3:
            import portable_early as engine
        elif month <= 5:
            import portable_spring as engine
        elif month <= 8:
            import portable_winter as engine
        else:
            import portable_autumn as engine
        if month == 10 and label == "3":
            result = engine.yearly(month, label, year, october_v2=True)
        else:
            result = engine.yearly(month, label, year)
        if month in (4, 5):
            name = "april" if month == 4 else "may"
            result.update(rule_file=f"portable/spring/{name}.json", rule_key=label)
        elif month in (6, 7, 8):
            result["rule_file"] = result.pop("rule")
        elif month in (9, 10, 11):
            result.update(
                rule_file=f"portable/autumn/month_{month:02}.json", rule_key=label
            )
            if month == 10 and label == "3":
                result.update(rule_file="portable/autumn/region3_v2.py", version="v2")
    if result.get("multiplier") is None:
        result.pop("multiplier", None)
    if "multiplier" in result and result["multiplier"] != base.get("multiplier"):
        raise ValueError(f"Conflicting budget for {month}/{label}/{year}")
    return {**base, **result}


def checksum(path):
    path = Path(path)
    if path.suffix in (".py", ".json"):
        return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return digest(path)


def verify_files(months):
    """Check local rules, fitted filters and reference files without network access."""
    files = read(ROOT / "policies/package.json")
    for key, expected in files.items():
        if checksum(ROOT / key) != expected:
            raise ValueError(
                f"Changed policy file {key}. Restore the complete release."
            )
    for m in months:
        if f"policies/yearly/{m:02}.json" not in files:
            raise ValueError(f"Missing settings for month {m}")


@lru_cache(12)
def years(month):
    return read(ROOT / f"policies/yearly/{month:02}.json")


def check_month(month, scope):
    settings = years(month)
    registered = registry()[str(month)]["entries"]
    if set(settings) != set(registered):
        raise ValueError("Incomplete regional settings")
    for r in scope:
        table = settings[r.label]
        for year in range(2021, 2027 if month == 12 else 2026):
            item = resolved(month, r.label, year)
            if table[str(year)] != item or not (ROOT / item["rule_file"]).is_file():
                raise ValueError(
                    f"Missing or inconsistent policy for {month}/{r.label}/{year}"
                )

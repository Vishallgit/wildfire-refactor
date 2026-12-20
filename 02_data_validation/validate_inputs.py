"""Check NetCDF inputs for one or all twelve monthly Australian wildfire models."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

try:
    import netCDF4
    import numpy as np
except ImportError as exc:
    sys.exit(f"{exc}\nInstall the packages in 02_data_validation/requirements.txt first.")

from data_checks import scan_group
from file_checks import GRID, REGISTER, TEMPERATURES, fields, identity, inspect_header
from generate_report import save_report, show_report
from temporal_checks import format_month, parse_month, required_months


READ_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError,
               AttributeError, ArithmeticError)


def status(record):
    if record["errors"]:
        return "FAIL"
    return "WARNING" if record["warnings"] else "PASS"


def template_payload(path, spec):
    with netCDF4.Dataset(str(path), "r") as ds:
        raw = np.ma.asarray(ds[spec.key][:])
        if not np.all(np.ma.getmaskarray(raw) | np.isnan(np.ma.getdata(raw))):
            raise ValueError("Template contains data. Every placeholder cell must be missing")


def plan(mode, year, months):
    selected = [s for s in fields() if mode in ("template", "train") or
                (mode == "forecast" and s.role != "target") or
                (mode == "evaluate" and s.role == "target")]
    if not selected:
        raise ValueError(f"Unknown mode {mode}")
    windows = {}
    required = {}
    for role in sorted({s.role for s in selected}):
        spans = [required_months(m, year, mode, role) for m in months]
        required[role] = sorted({date for span in spans for date in span})
        if required[role]:
            windows[role] = {format_month(year * 100 + m): [format_month(span[0]), format_month(span[-1])]
                             for m, span in zip(months, spans)}
    return selected, required, windows


def validate(data_dir, mode, year, months, *, headers_only=False, max_missing_pct=None,
             shape=GRID, progress=None):
    """Validate read-only. The shape argument supports miniature test grids."""
    root = Path(data_dir).expanduser().resolve()
    template = mode == "template"
    if max_missing_pct is not None and not 0 <= max_missing_pct <= 100:
        raise ValueError("Maximum missing percentage must be between 0 and 100")
    if (headers_only or template) and max_missing_pct is not None:
        raise ValueError("A missing-value limit requires a full scan")
    if not template and not months:
        raise ValueError("Choose at least one target month")
    if template and (months or headers_only or year is not None):
        raise ValueError("Template mode checks all placeholders without a month, year or --headers-only")
    months = sorted(set(months))
    selected, required, windows = plan(mode, year, months)
    report = dict(mode=mode, year=year, months=months, data_dir=str(root), windows=windows,
                  started_utc=datetime.now(timezone.utc).isoformat(), max_missing_pct=max_missing_pct,
                  scan="template" if template else "headers" if headers_only else "full",
                  warnings=[], errors=[], files=[])
    results = {}
    indices = {}
    before = {}
    seen = {}
    if not root.is_dir():
        report["errors"].append(f"Input directory not found: {root}")

    for spec in selected:
        path = root / spec.path
        item = dict(name=spec.name, path=spec.path, role=spec.role, errors=[], warnings=[],
                    layers=[], values_checked=False)
        results[spec.name] = item
        try:
            if not path.is_file():
                raise ValueError("Required file is missing or unreadable")
            stamp = before[spec.name] = identity(path)
            item.update(bytes=stamp[2], modified_ns=stamp[3])
            if stamp[1]:
                other = seen.setdefault(stamp[:2], spec.name)
                if other != spec.name:
                    raise ValueError(f"Same physical file as {other}. Check the file mapping")
            indices[spec.name] = inspect_header(path, spec, required[spec.role], item, template, shape)
            if template:
                template_payload(path, spec)
                item["values_checked"] = True
        except READ_ERRORS as exc:
            item["errors"].append(str(exc))

    # Never inspect the target directory when checking a forecast.
    expected = {root / s.path for s in selected}
    for folder in sorted({p.parent for p in expected}):
        try:
            if folder.is_dir():
                for path in sorted(folder.iterdir()):
                    if path.suffix.lower() in {".nc", ".nc4"} and path not in expected:
                        report["warnings"].append(f"Unused NetCDF file: {path.relative_to(root)}")
        except OSError as exc:
            report["warnings"].append(f"Could not check for extra files in {folder.name}: {exc}")

    if not template and not headers_only:
        if report["errors"] or any(row["errors"] for row in results.values()):
            report["warnings"].append("Value checks skipped. Correct the header or file errors and rerun")
        else:
            groups = [[s] for s in selected if s.name not in TEMPERATURES]
            temps = [s for s in selected if s.name in TEMPERATURES]
            if temps:
                groups.append(temps)
            for group in groups:
                if progress:
                    progress(", ".join(s.name for s in group))
                try:
                    for spec in group:
                        if identity(root / spec.path) != before[spec.name]:
                            raise ValueError(f"{spec.name} changed after header inspection")
                    scan_group(root, group, results, indices, required[group[0].role],
                               shape, max_missing_pct)
                    for spec in group:
                        results[spec.name]["values_checked"] = True
                except READ_ERRORS as exc:
                    for spec in group:
                        results[spec.name]["errors"].append(f"Scan failed: {exc}")

    for spec in selected:
        item = results[spec.name]
        if spec.name in before:
            try:
                if identity(root / spec.path) != before[spec.name]:
                    item["errors"].append("File changed during validation")
            except OSError as exc:
                item["errors"].append(f"Cannot recheck file identity: {exc}")
        item["status"] = status(item)
        report["files"].append(item)
    flags = {status(report)} | {row["status"] for row in report["files"]}
    report["status"] = "FAIL" if "FAIL" in flags else "WARNING" if "WARNING" in flags else "PASS"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REGISTER.parent, help="Root of the input folders")
    parser.add_argument("--mode", choices=("forecast", "train", "evaluate", "template"), default="forecast")
    parser.add_argument("--month", help="January, Jan, 01, 1 or all")
    parser.add_argument("--year", type=int, help="Target year, 2021 or later")
    parser.add_argument("--headers-only", action="store_true", help="Skip all raster value checks")
    parser.add_argument("--max-missing-pct", type=float, help="Optional whole-grid limit per layer, 0 to 100")
    parser.add_argument("--strict", action="store_true", help="Return exit code 1 for warnings too")
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/input_validation"),
                        help="Parent folder for a new timestamped report")
    args = parser.parse_args(argv)
    if args.mode == "template":
        if args.month is not None:
            parser.error("Omit --month in template mode")
        months = []
    else:
        if not args.month or args.year is None:
            parser.error("Specify --month and --year for forecast, train or evaluate")
        try:
            months = list(range(1, 13)) if args.month.strip().lower() == "all" else [parse_month(args.month)]
        except ValueError as exc:
            parser.error(str(exc))
    if args.report_dir.expanduser().resolve().is_relative_to(args.data_dir.expanduser().resolve()):
        parser.error("Choose a report directory outside the input directory")
    try:
        report = validate(args.data_dir, args.mode, args.year, months,
                          headers_only=args.headers_only, max_missing_pct=args.max_missing_pct,
                          progress=lambda names: print(f"Scanning {names}", flush=True))
        report["strict"] = args.strict
        directory = save_report(report, args.report_dir.expanduser())
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    show_report(report, directory)
    return int(report["status"] == "FAIL" or (args.strict and report["status"] == "WARNING"))


if __name__ == "__main__":
    sys.exit(main())

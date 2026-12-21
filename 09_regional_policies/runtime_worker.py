"""Run a verified policy engine with a private Python module namespace."""

from contextlib import redirect_stdout
import json
import sys

import numpy as np


def main():
    if not __debug__:
        raise RuntimeError("Use Python without optimisation so native checks remain enabled")
    job = json.load(sys.stdin)
    month = job["month"]
    with redirect_stdout(sys.stderr):
        if month <= 8:
            import monthly_runtime
            label = job["label"]
            branches = monthly_runtime.select(**job)
            results = {label: branches}
        else:
            import autumn_runtime
            job["pins"] = {int(k): v for k, v in job["pins"].items()}
            results = autumn_runtime.select(**job)
    # A dedicated stdout stream prevents runtime messages entering the arrays.
    from io import BytesIO
    stream = BytesIO()
    arrays = {f"{label}_{i}": a for label, branches in results.items()
              for i, a in enumerate(branches)}
    np.savez(stream, **arrays)
    sys.stdout.buffer.write(stream.getvalue())


if __name__ == "__main__":
    main()

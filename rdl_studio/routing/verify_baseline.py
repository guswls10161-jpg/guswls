"""Exercise a fresh four-layer fallback computation, with no archived plans."""
import hashlib
import json
from pathlib import Path

from . import solve, validate_result


def check_all():
    samples = Path(__file__).resolve().parents[1] / "samples"
    folders = sorted(f.parent for f in samples.glob("*/*.yaml"))
    if len(folders) != 9:
        raise ValueError("Expected nine input folders.")
    for path in folders:
        runs = []
        for _ in range(2):
            result = solve(path, mode="baseline", seed=30)
            checked = validate_result(path, result, mode="baseline", seed=30)
            if checked["details"]["assignment"]["source"] not in ("periodic+HiGHS", "sparse+HiGHS"):
                raise ValueError("Unexpected precomputed assignment.")
            payload = json.dumps(checked["routes"], separators=(",", ":"), allow_nan=False)
            runs.append(dict(valid=checked["valid"], objective=checked["objective"],
                             calls=checked["calls"],route_sha=hashlib.sha256(payload.encode()).hexdigest()))
        differences = [key for key in runs[0] if runs[0][key] != runs[1][key]]
        if not all(r["valid"] for r in runs):
            differences.append("invalid")
        yield dict(problem=path.name, **runs[0], differences=differences)


if __name__ == "__main__":
    failed = 0
    for comparison in check_all():
        print(json.dumps(comparison), flush=True)
        failed += bool(comparison["differences"])
    raise SystemExit(int(bool(failed)))


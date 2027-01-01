"""Isolated strict inference CLI. Nothing connects to the app database."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import decide


def main():
    opts = argparse.ArgumentParser(description="RDL strategy inference on the three raw files")
    opts.add_argument("problems", nargs="+", type=Path)
    opts.add_argument("--output", type=Path, required=True, help="new JSON output file")
    opts.add_argument("--runtime-root", type=Path, default=Path(__file__).resolve().parents[2])
    opts.add_argument("--graph-only", action="store_true", help="explicitly skip GPU evaluation")
    args = opts.parse_args()
    if args.output.exists():
        opts.error("choose a new output file")
    with TemporaryDirectory(prefix="rdl_decision_") as td:
        root = args.runtime_root.resolve()
        # Empty policy directory pins the shipped post-training weights.
        os.environ["RDL_CHECKPOINT_DIR"] = str(Path(td) / "original")
        client = None
        if not args.graph_only:
            from intelligence.chat.qwen_client import Qwen

            os.environ.setdefault("RDL_QWEN_DIR", str(root / "models/Qwen3-8B"))
            os.environ.setdefault("RDL_GPU_LIB", str(root / "runtime/gpu_packages"))
            client = Qwen(td)
        results = []
        try:
            for path in args.problems:
                result = decide(path, client, require_qwen=not args.graph_only)
                results.append(dict(problem=str(path), decision=result))
                print(path.name, result["arm"], result["policy"], flush=True)
        finally:
            if client is not None:
                client.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()


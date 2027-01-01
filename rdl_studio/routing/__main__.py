"""CLI with a single UTF-8 JSON reply. Errors go to stderr."""

import argparse
import json
import sys
from pathlib import Path

from . import audit, solve, validate_input
from .native_router import build


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    for name in ("audit", "solve", "validate"):
        p = sub.add_parser(name)
        p.add_argument("problem_dir", type=Path)
        if name == "audit":
            p.add_argument("routes", type=Path)
        if name == "solve":
            p.add_argument("--mode", default=None)
            p.add_argument("--seed", type=int, default=30)
            p.add_argument("--region", nargs=4, type=float)
            p.add_argument("--focus", nargs="*", default=[])
            p.add_argument("--anchor", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        return {"library": str(build())}
    if args.command == "validate":
        return validate_input(args.problem_dir)
    if args.command == "audit":
        if args.routes.stat().st_size > 8 * 1024**2:
            raise ValueError("배선 경로 파일의 크기가 8 MB를 넘습니다.")
        return audit(args.problem_dir, json.loads(args.routes.read_bytes()))
    if args.anchor and args.anchor.stat().st_size > 8 * 1024**2:
        raise ValueError("배선 경로 파일의 크기가 8 MB를 넘습니다.")
    if args.mode is None and not (args.anchor or args.focus or args.region):
        from precision.gateway import solve as full_solve

        path = args.problem_dir.resolve()
        work = Path.cwd() / "runtime" / "proofs"
        import uuid
        result = full_solve(path, jobdir=work / uuid.uuid4().hex)
        if result:
            return result
    args.mode = args.mode or "baseline"
    anchor = json.loads(args.anchor.read_bytes()) if args.anchor else None
    return solve(args.problem_dir, args.mode, args.focus, args.seed, args.region, anchor)


if __name__ == "__main__":
    try:
        sys.stdout.buffer.write(
            (json.dumps(main(), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        )
    except (ValueError, RuntimeError, OSError, RecursionError) as exc:
        sys.stderr.buffer.write((str(exc) + "\n").encode("utf-8"))
        raise SystemExit(2)

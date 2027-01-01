"""Negative checks on throwaway copies of freshly generated small_1 evidence.

Run from the Studio root in a dedicated process, with Python -B and no -O.
The mathematical tests deliberately bypass receipt hashes. Each rejection
must come from re-evaluating the actual proof or physical route.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zlib

from .audit_cli import (WORKER, input_hashes, instance, read, require, verify_packet,
                        verify_primary, verify_selection)


def check_copy(root, board, certificate):
    folder = root / "public" / "fixed" / board
    case = instance(root / "data/ASK_competition", board) / "problem"
    outcomes = {}

    def run(name, expected="REJECTED"):
        try:
            result = certificate.audit_cert(folder, write=False)
            actual = "PASS" if result["full"] else "OPEN"
        except (ValueError, AssertionError):
            actual = "REJECTED"
        print(name, actual, flush=True)
        require(actual == expected, f"{name}: expected {expected}, got {actual}")
        outcomes[name] = actual

    def mutate(name, filename, edit):
        path = folder / filename
        raw = path.read_bytes()
        packed = path.suffix == ".z"
        doc = json.loads(zlib.decompress(raw) if packed else raw)
        edit(doc)
        edited = json.dumps(doc, separators=(",", ":")).encode()
        path.write_bytes(zlib.compress(edited) if packed else edited)
        try:
            run(name)
        finally:
            path.write_bytes(raw)

    run("clean", "PASS")
    changed = case / "C4_candidate.csv"
    old = changed.read_bytes()
    changed.write_bytes(old + b"\n")
    try:
        run("changed_input_bytes")
    finally:
        changed.write_bytes(old)

    def wire(routes):
        routes[0]["m1"][0] = routes[0]["m1"][1]

    def target(doc):
        doc["pair"][0] += 1

    def bound(doc):
        doc["leaves"][0]["bound"] += 1

    def dual(doc):
        doc["tree"]["bb"]["v"] += 1

    def cut(doc):
        doc["tree"]["cg"][0][0][0] = 1

    mutate("zero_length_wire", "route.json", wire)
    mutate("changed_target", "target.json", target)
    mutate("missing_partition", "partition.z", lambda d: d["leaves"].pop())
    mutate("wrong_cell_bound", "partition.z", bound)
    mutate("wrong_dual_bound", "proof/0.z", dual)
    mutate("invalid_cut_denominator", "proof/0.z", cut)
    region = folder / "proof/0.z"
    hidden = region.with_suffix(".absent")
    region.rename(hidden)
    try:
        run("missing_branch", "OPEN")
    finally:
        hidden.rename(region)
    run("restored", "PASS")
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True, help="small_1 job directory")
    parser.add_argument("--report", type=Path, required=True, help="new JSON file")
    args = parser.parse_args()
    require(__debug__ and sys.dont_write_bytecode, "Use -B and no -O")
    require(not args.report.exists(), "Choose a fresh report filename")
    job = args.job.resolve()
    board = "small_1"
    source = instance(job / "data" / "ASK_competition", board) / "problem"
    hashes = input_hashes(source, board)
    packet = verify_packet(job / "public", board, hashes)
    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="negative-check-") as tmp:
        root = Path(tmp).resolve()
        require(not root.is_relative_to(job), "Expected an isolated test directory")
        shutil.copytree(source, instance(root / "data" / "ASK_competition", board) / "problem")
        fixed = Path("public") / "fixed" / board
        shutil.copytree(job / fixed, root / fixed)
        os.chdir(root)
        try:
            sys.path.insert(0, str(WORKER.parent))
            import worker

            require(Path(worker.__file__).resolve() == WORKER, "Unexpected worker path")
            worker.init()
            require("cuts20" not in sys.modules, "Cut selector loaded during replay")
            checks = check_copy(root, board, worker.run.certificate)
        finally:
            os.chdir(original)
    require(verify_packet(job / "public", board, hashes) == packet, "Source evidence changed")
    pair, _, _, prefix, physical = packet
    def selection(doc):
        return verify_selection(job, board, hashes, doc, pair, prefix, physical)
    selected = selection(read(job / "result.json"))
    for name in ("changed_prefix_digest", "changed_winner", "forged_call_count", "claimed_recovery"):
        doc = read(job / "result.json")
        if name == "changed_prefix_digest":
            doc["details"]["assignment"]["digest"] = "0" * 64
        elif name == "changed_winner":
            doc["details"]["chosen"] = "repair"
        elif name == "forged_call_count":
            doc["calls"] += 1
        else:
            doc["details"]["failures"].append("missing_plan")
        try:
            selection(doc)
        except ValueError:
            checks[name] = "REJECTED"
            print(name, checks[name], flush=True)
        else:
            raise ValueError(f"Accepted {name}")
    if selected["pipeline"] == "legacy_primary":
        primary = job / "primary.json"
        doc = read(primary)
        verify_primary(job, board, hashes, doc, False)
        for name in ("stale_assignment", "changed_arm"):
            doc = read(primary)
            if name == "stale_assignment":
                doc["details"]["assignment"]["digest"] = "0" * 64
            else:
                doc["details"]["arm"] = "invalid"
            try:
                verify_primary(job, board, hashes, doc, False)
            except ValueError:
                checks[name] = "REJECTED"
                print(name, checks[name], flush=True)
            else:
                raise ValueError(f"Accepted {name}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = dict(status="PASS", board=board, pipeline=selected["pipeline"],
                  input_sha256=hashes, checks=checks)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

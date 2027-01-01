"""Public evidence, new CSVs and measured feedback with no production state.

Run as pytest for input and boundary checks. Run directly from the package
root for real CPU routing and a machine-readable report.
"""

import argparse
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

import routing
from workflows import attachments, optimality as proofs

SAMPLES = ROOT / "samples"


def files_for(board):
    return {
        f.name: f.read_bytes()
        for f in (SAMPLES / board).iterdir()
        if f.suffix in {".yaml", ".csv"}
    }


def remove_three(board, routes):
    """Remove 3 actually assigned terminals, making the old path infeasible."""
    files = files_for(board)
    removed = {tuple(r["m1"][0]) for r in routes[:3]}
    lines = files["C4_candidate.csv"].decode("utf-8-sig").splitlines()
    rows = [r for r in lines[1:] if tuple(map(int, r.split(",")[1:])) not in removed]
    assert len(rows) == len(lines) - 4
    files["C4_candidate.csv"] = ("\n".join(lines[:1] + rows) + "\n").encode()
    return files, sorted(removed)


def test_nine_distinct_raw_inputs(tmp_path):
    seen = set()
    for size in ("small", "medium", "large"):
        for index in (1, 2, 3):
            board = f"{size}_{index}"
            inputs = files_for(board)
            assert len(inputs) == 3
            inputs, extras, paths = attachments.split(inputs.items())
            assert not extras and paths is None
            for name, raw in inputs.items():
                (tmp_path / name).write_bytes(raw)
            signature = routing.validate_input(tmp_path)["signature"]
            assert signature == routing.validate_input(SAMPLES / board)["signature"]
            seen.add(signature)
    assert len(seen) == 9


def test_changed_input_and_bound(tmp_path):
    import pytest

    for name, raw in files_for("small_1").items():
        (tmp_path / name).write_bytes(raw)
    signature = routing.validate_input(tmp_path)["signature"]
    fresh = routing.solve(tmp_path)
    trial = proofs.checked(tmp_path, fresh, signature)
    assert trial["valid"] and not trial.get("proof")
    # This is an intentionally fabricated metadata envelope, not a
    # certificate. Exercise the *rejection* of altered fields independently
    # of the kernel's own fresh replay, covered by the HTTP test.
    bound = trial["objective"]
    envelope = dict(
        verified=True, archived=False, gap=0, unresolved=0,
        signature=signature, route_sha=proofs._digest(trial["routes"]),
        exact_pair=trial["objective_pair"], lower_bound=bound, objective=bound,
    )
    for edit in (
        {"exact_pair": [0, 0]}, {"lower_bound": bound + 0.001},
        {"verified": False}, {"gap": 0.1}, {"unresolved": 1},
        {"signature": "0" * 64}, {"route_sha": "1" * 64}, {"archived": True},
    ):
        with pytest.raises(ValueError):
            proofs.checked(tmp_path, dict(trial, proof={**envelope, **edit}), signature)
    changed, _ = remove_three("small_1", trial["routes"])
    (tmp_path / "C4_candidate.csv").write_bytes(changed["C4_candidate.csv"])
    assert routing.validate_input(tmp_path)["signature"] != signature
    with pytest.raises(ValueError):
        routing.audit(tmp_path, trial["routes"])
    config = next(tmp_path.glob("*.yaml"))
    config.write_bytes(config.read_bytes().replace(b"minimization", b"maximization"))
    with pytest.raises(ValueError):
        routing.validate_input(tmp_path)


def test_sparse_candidates_direct_assignment(tmp_path):
    """Each periodic mask removes a necessary terminal from this tiny board."""
    import pytest
    import yaml
    from routing.c4_assignment import restricted

    cfg = yaml.safe_load(next((SAMPLES / "small_1").glob("*.yaml")).read_bytes())
    cfg["signal"]["N"] = cfg["signal"]["G1"] = 3
    (tmp_path / "board.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (tmp_path / "micro_bump.csv").write_text(
        "group,micro_id,micro_x,micro_y\nG1,0001,336,2208\nG1,0002,480,2208\nG1,0003,624,2208\n",
        encoding="utf-8",
    )
    (tmp_path / "C4_candidate.csv").write_text(
        "candidate_id,C4_x,C4_y\n0,304,1960\n1,456,1960\n2,608,1960\n",
        encoding="utf-8",
    )
    result = routing.solve(tmp_path)
    assert result["details"]["assignment"]["source"] == "sparse+HiGHS"
    assert result["valid"] and routing.audit(tmp_path, result["routes"])["valid"]
    # All seven pads lie in one 3x3 window. No seed may relax its capacity.
    packed = [(152 * (i % 3), 152 * (i // 3)) for i in range(7)]
    with pytest.raises(ValueError):
        restricted(
            packed,
            None,
            {i: [i] for i in range(7)},
            {i: {i: 1.0} for i in range(7)},
            1.0,
            16,
        )


def test_upload_limits():
    import pytest

    files = {k: b"\xef\xbb\xbf" + v.removeprefix(b"\xef\xbb\xbf")
             for k, v in files_for("small_1").items()}
    uploaded, _, _ = attachments.split(files.items())
    assert uploaded["input_board.yaml"] == files["input_small_1.yaml"]
    for name in ("micro_bump.csv", "C4_candidate.csv"):
        assert uploaded[name] == files[name]

    for filename, value in [
        ("id.csv", b"netname,netname\nA,A\n"),
        ("route.json", b'[{"m1":[],"m1":[]}]'),
        ("route.json", b'{"proof":{"verified":true}}'),
        ("read.py", b""),
    ]:
        with pytest.raises(ValueError):
            attachments.split([(filename, value)])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as target:
        for i in range(13):
            target.writestr(f"{i}.csv", b"netname\nG1_0001\n")
    with pytest.raises(ValueError):
        attachments.split([("a.zip", buf.getvalue()), ("b.zip", buf.getvalue())])
    with pytest.raises(ValueError):
        attachments.bounds(
            dict(kind="box", layers=["m1"], points=[[0, 0], [10, float("inf")]]),
            dict(width=500, height=500),
        )


def compare_record(service, store, c, consent):
    before = c["best"]["objective"]
    initial = store.digest(c["best"]["routes"])
    consent_status = service.advisor.recovery.status()["revision"]
    request = "C4를 재배정해서 검증해 줘" if consent else "C4를 고정하고 먼저 배선해 줘"
    service.chat(
        c, request, [], None, [("targets.csv", b"netname\nG1_0001\nG1_0002\n")]
    )
    assert c["proposal"] and set(c["proposal"]["focus"]) == {"G1_0001", "G1_0002"}
    service.compare(c, learn=consent)
    exp = c["experiments"][-1]
    trials = exp["results"]
    assert trials[0]["calls"] == 0 and all(r["calls"] > 0 for r in trials[1:])
    assert all(r["details"]["starting_route_sha"] == initial for r in trials)
    assert len({r["details"]["assignment"]["digest"] for r in trials}) == 1
    assert all(len(r["checks"]) == 2 for r in trials if r["valid"])
    assert exp["learning"]["consent"] is consent
    assert service.advisor.recovery.status()["revision"] == consent_status + int(exp["learning"]["updated"])
    assert c["best"]["objective"] <= before
    if consent:
        assert exp["learning"]["updated"] == exp["adopted"]
    else:
        assert not exp["learning"]["updated"] and "deep" not in exp["learning"]
        assert store.digest(c["best"]["routes"]) == initial
    return dict(
        calls=[r["calls"] for r in trials],
        start=exp["starting_assignment"],
        model=exp["model"],
        seed=exp["seed"],
        learning=exp["learning"],
        adopted=exp["adopted"],
        before=before,
        after=c["best"]["objective"],
        checked=[
            dict(
                mode=t["mode"],
                valid=t["valid"],
                objective=t["objective"],
                missing=len(t["missing"]),
                seconds=t["seconds"],
            )
            for t in trials
        ],
    )


def report(service, store):
    assert not service.advisor.qwen.enabled
    store.initialize()
    totals = dict(public={}, changed={}, comparisons={})
    keep = {}
    for key in service.samples():
        start = time.monotonic()
        c = store.load(service.sample(key, blocking=True))
        elapsed = time.monotonic() - start
        b = c["best"]
        assert (
            c["status"] == "done"
            and c["proof"] == b["proof"]
            and c["reference"] is None
            and c["precision"]["status"] == "proved"
            and c["proof"]["archived"] is False
            and c["proof"]["signature"] == c["meta"]["signature"]
            and c["proof"]["route_sha"] == store.digest(b["routes"])
        )
        assert (
            b["valid"]
            and not b["missing"]
            and b["routes"]
            and not c.get("initial_search")
        )
        assert b["objective"] == c["proof"]["lower_bound"]
        assert b["objective_pair"] == c["proof"]["exact_pair"]
        totals["public"][key] = dict(
            nets=len(b["routes"]),
            checks=b["checks"],
            load_seconds=elapsed,
            bends=b["bends"],
            length=b["length"],
            **c["proof"],
        )
        print(key, "verified", b["objective"], flush=True)
        if key.endswith("_1"):
            keep[key] = c
    public = keep["small_1"]
    invited = store.load(
        service.new_case(
            "same", "upload", "files", files_for("small_1"), None, blocking=True
        )
    )
    assert invited["precision"]["status"] == "proved"
    assert invited["proof"]["archived"] is False
    assert invited["proof"]["exact_pair"] == public["proof"]["exact_pair"]
    copy_case = store.load(
        service.new_case(
            "copy",
            "upload",
            "files",
            files_for("small_1"),
            public["best"]["routes"],
            blocking=True,
        )
    )
    assert copy_case["best"]["mode"] == "imported"
    assert copy_case["proof"] is None and not copy_case["best"].get("proof")
    assert copy_case["precision"]["status"] == "imported"
    totals["identical_upload_verified"] = True
    service.chat(public, "이게 정말 최적해가 맞아?", [], None, [])
    msg = public["turns"][-1]["text"]
    assert "전역 최적해" in msg and not public["proposal"]
    totals["public_answer"] = msg
    totals["comparisons"]["public_opt_out"] = compare_record(
        service, store, public, False
    )
    for key, parent in keep.items():
        previous = store.digest(store.load(parent["id"])["best"])
        files, removed = remove_three(key, parent["best"]["routes"])
        inputs, other, paths = attachments.split(files.items())
        assert not other and paths is None
        new = store.load(
            service.new_case("new", "upload", "files", inputs, None, blocking=True)
        )
        assert (
            new["status"] == "done"
            and new["proof"] is None
            and new["reference"] is None
        )
        assert new["meta"]["signature"] != parent["meta"]["signature"]
        assert new["best"]["valid"] and "proof" not in new["best"]
        assert not set(removed).intersection(
            tuple(r["m1"][0]) for r in new["best"]["routes"]
        )
        assert all(
            t["assignment"] == "periodic+HiGHS" for t in new["initial_search"]["trials"]
        )
        checked = routing.audit(store.folder(new), new["best"]["routes"])
        assert checked["objective_pair"] == new["best"]["objective_pair"]
        totals["changed"][key] = dict(
            removed_c4=removed,
            checks=checked["checks"],
            verified_optimal=False,
            objective=checked["objective"],
            bends=checked["bends"],
            length=checked["length"],
            **new["initial_search"],
        )
        print(key, "new CSV checked", checked["objective"], flush=True)
        if key == "small_1":
            service.chat(new, "이게 정말 최적해가 맞아?", [], None, [])
            text = new["turns"][-1]["text"]
            assert "증명" in text and "전역 최적해입니다" not in text
            totals["changed_answer"] = text
            totals["comparisons"]["changed_opt_in"] = compare_record(
                service, store, new, True
            )
        assert store.digest(store.load(parent["id"])["best"]) == previous
    totals["metadata"] = dict(
        protocol="9 packaged boards, new CSVs omit first 3 occupied C4s on 3 boards, CPU",
        consent="Synthetic test requests only, disposable repair database",
        scope="Fresh raw inputs, branch and proof replay. No archived reference.",
        score="Use precision.audit_cli for independent scoring after all solves.",
    )
    return totals


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--report", required=True, type=Path)
    dest = args.parse_args().report
    (ROOT / "runtime").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "runtime", prefix="proof-qa-") as tmp:
        env = dict(
            RDL_DATA=tmp,
            RDL_PREHEAT="0",
            RDL_QWEN_DIR="",
            RDL_STORE_URL="",
            RDL_STORE_KEY="",
            RDL_CHECKPOINT_DIR=str(Path(tmp) / "policy" / "continual"),
            PYTHONDONTWRITEBYTECODE="1",
            DATABASE_URL="sqlite:///" + Path(tmp).as_posix() + "/qa.db",
        )
        with patch.dict(os.environ, env):
            from workflows import application as service
            from storage import projects as store

            assert store.BASE == Path(tmp).resolve()
            try:
                results = report(service, store)
            finally:
                service.PRECISION_POOL.shutdown()
                service.SCHEDULER.shutdown()
                service.advisor.close()
                store.DB.dispose()
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "utf-8",
    )


if __name__ == "__main__":
    main()

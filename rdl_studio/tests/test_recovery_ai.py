"""Isolated recovery tests. No application, operational DB, model, or server."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json

import pytest

import routing
from routing.input_validation import SPEC
from intelligence.recovery import Recovery, infer_recovery


def digest(routes):
    raw = json.dumps(routes, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def make_case(path, triple=False):
    path.mkdir()
    micro = [(720, 88), (672, 88), (624, 88)] if triple else [(144, 208)]
    cfg = dict(layout=dict(L=4, W=1024, H=512), eta=25, spec=SPEC,
               signal=dict(N=len(micro), K=1, G1=len(micro)),
               placement=dict(q=3, p=6),
               routing=dict(rho=dict(M1=0.2, M2=None, M3=None, M4=None), sigma={}))
    (path / "input.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    (path / "C4_candidate.csv").write_text(
        "candidate_id,C4_x,C4_y\na,80,80\nb,232,80\nc,384,80\n", encoding="utf-8")
    (path / "micro_bump.csv").write_text(
        "group,micro_id,micro_x,micro_y\n" +
        "".join(f"G1,private{i},{x},{y}\n" for i, (x, y) in enumerate(micro)), encoding="utf-8")
    return path


@pytest.fixture
def attempts(tmp_path):
    from precision.primary.intervene import assignment_digest, start_plan

    path = make_case(tmp_path / "problem")
    old = [dict(netname="G1_private0", m1=[[80, 80], [112, 80]],
                m2=[[112, 80], [176, 80]], m3=[[176, 80], [176, 208]],
                m4=[[176, 208], [144, 208]])]
    new = [dict(netname="G1_private0", m1=[[80, 80], [112, 80]],
                m2=[[112, 80], [144, 80]], m3=[[144, 80], [144, 144]],
                m4=[[144, 144], [144, 208]])]
    case = routing.load_case(path)
    plan, source = start_plan(case, old)
    details = dict(signature=case.signature, seed=30, engine="precision_repair", incumbent_paths=1,
                   assignment=dict(source=source, digest=assignment_digest(plan)),
                   starting_route_sha=digest(old), soft_region=None)
    before = dict(routing.audit(path, old), routes=old, missing=[], calls=0,
                  mode="existing", details=deepcopy(details))
    after = dict(routing.audit(path, new), routes=new, missing=[], calls=15, focus=[],
                 mode="fixed", seconds=0.1, details=deepcopy(details))
    return path, before, after


class Local:
    def __init__(self, check):
        self.check = check
        self.calls = []

    def infer(self, request):
        self.calls.append(request)
        if self.check == "error":
            raise TimeoutError
        return dict(check=self.check, reply="잘못된 지시", action="swap", verified=True)


def test_math_gate_and_no_automatic_learning(attempts, tmp_path):
    path, _, _ = attempts
    model = Local("swap")
    service = Recovery(tmp_path / "state", model)
    for stage, expected in [("missing_plan", "narrow"), ("physical", "priority")]:
        r = service.analyze(path, dict(failure=stage))
        assert r["action"] == expected and not r["verified"] and not r["qwen"]
        assert "잘못된 지시" not in r["message"] and not r["learned"]
    timed = service.analyze(path, dict(failure="physical", details=dict(timeout=True, raw_calls=1234)))
    assert "시간 제한" in timed["message"] and "1,234회" in timed["message"]
    assert model.calls[-1]["recovery"]["counts"]["기록된 원본 배선 호출 수"] == 1234
    with pytest.raises(ValueError):
        service.analyze(path, {"failure": "triple", "details": {"triple": "충돌입니다"}})
    with pytest.raises(ValueError):
        service.analyze(path, {"failure": "missing_plan"}, allowed=("alternate",))
    assert service.status()["samples"] == 0 and not (tmp_path / "state").exists()


def test_detected_triple_and_model_review(tmp_path):
    path = make_case(tmp_path / "problem", triple=True)
    hit = dict(axis="x", direction=1, transverse_um=[80, 88], outside_to_inside=[0, 1, 2],
               exact_axial_ticks=[152, 102, 52], exact_diagonal_ticks=8, in_layer_bends=0)
    model = Local("nested")
    service = Recovery(tmp_path / "policy", model)
    result = service.analyze(path, dict(failure="triple", details=dict(triple=[hit])))
    assert result["qwen"] and result["check"] == "nested" and result["action"] == "swap"
    assert result["evidence"]["triples"] == 1 and "현재 C4" in result["message"]
    assert "잘못된 지시" not in result["message"] and not result["verified"]
    wrong = dict(hit, exact_axial_ticks=[151, 102, 52])
    with pytest.raises(ValueError):
        service.analyze(path, dict(failure="triple", details=dict(triple=[wrong])))
    assert not service.db.exists()


@pytest.mark.parametrize("value", ["swap", "avoid", "error", "unchecked", None])
def test_unavailable_or_out_of_scope_model(attempts, tmp_path, value):
    path, before, _ = attempts
    ai = Recovery(tmp_path, Local(value))
    report = ai.analyze(path, before, allowed=("fixed", "avoid"))
    assert report["action"] == "fixed" and report["source"] == "rules"
    assert report["evidence"]["detours"] == 1 and not ai.db.exists()
    with pytest.raises(ValueError):
        ai.analyze(path, before, allowed=("avoid",), region=[0, 0, 5000, 6000])
    with pytest.raises(ValueError):
        ai.analyze(path, before, allowed=("rank",))


def test_model_receives_aggregate_observations_only(attempts, tmp_path):
    path, before, _ = attempts
    before["details"]["trial_failures"] = {"G1_private0": 2, "foreign": 10}
    before["details"]["log"] = "do not send this"
    model = Local("fixed")
    service = Recovery(tmp_path, model)
    report = service.analyze(path, before, allowed=("fixed", "priority"),
                             focus=["G1_private0"], region=[4, 8, 96, 120])
    assert report["source"] == "qwen" and report["action"] == "fixed"
    assert report["evidence"]["repeated"] == 1
    request, = model.calls
    assert set(request) == {"recovery"}
    encoded = json.dumps(request, ensure_ascii=False)
    assert all(name not in encoded for name in ("private0", "do not send", "signature", "routes",
                                                 "rank_only", "message", "assigned", "120"))
    packet = request["recovery"]
    assert infer_recovery(lambda a, b, n: [1, 2], packet) == {"check": "fixed"}
    assert infer_recovery(lambda a, b, n: [1, 1], packet) == {}
    assert infer_recovery(lambda a, b, n: [float("nan"), 2], packet) == {}
    assert not service.db.exists()


def test_opted_in_gain_changes_future_suggestion_once(attempts, tmp_path):
    path, before, after = attempts
    state = tmp_path / "state"
    ai = Recovery(state, Local("alternate"))
    assert ai.analyze(path, before)["action"] == "alternate"
    out = ai.learn("first event", path, before, "fixed", after)
    assert out["updated"] and out["revision"] == 1
    assert not ai.learn("first event", path, before, "fixed", after)["updated"]
    assert not ai.learn("new event id", path, before, "fixed", after)["updated"]
    restarted = Recovery(state, Local("alternate"))
    proposal = restarted.analyze(path, before)
    assert proposal["learned"] and proposal["source"] == "memory" and proposal["action"] == "fixed"
    assert not proposal["verified"] and restarted.status()["samples"] == 1
    assert restarted.analyze(path, before, allowed=("alternate",))["action"] == "alternate"
    assert not restarted.analyze(path, before, focus=["G1_private0"])["learned"]
    assert not restarted.analyze(path, dict(failure="physical"))["learned"]
    data = ai.db.read_bytes()
    assert b"private0" not in data and b"first event" not in data and b"m1" not in data


def test_parallel_duplicate_is_idempotent(attempts, tmp_path):
    path, before, after = attempts
    ai = Recovery(tmp_path / "state")
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda i: ai.learn(str(i), path, before, "fixed", after), range(4)))
    assert sum(r["updated"] for r in results) == 1 and ai.status()["revision"] == 1


def test_renamed_signals_cannot_inflate_learning(attempts, tmp_path):
    path, before, after = attempts
    ai = Recovery(tmp_path / "state")
    assert ai.learn("original", path, before, "fixed", after)["updated"]
    bumps = path / "micro_bump.csv"
    bumps.write_text(bumps.read_text("utf-8").replace("private0", "other"), encoding="utf-8")
    for item in (before, after):
        item["routes"][0]["netname"] = "G1_other"
        item["details"]["signature"] = routing.load_case(path).signature
        item["details"]["starting_route_sha"] = digest(before["routes"])
    assert not ai.learn("different event", path, before, "fixed", after)["updated"]
    assert ai.status()["boards"] == ai.status()["revision"] == 1


@pytest.mark.parametrize("action", ["fixed", "priority", "avoid", "alternate", "reassign"])
def test_real_precision_repair_is_eligible_only_after_audit(attempts, tmp_path, action):
    from precision.primary.intervene import solve

    path, before, _ = attempts
    ai = Recovery(tmp_path / "state")
    region = [120, 120, 160, 144] if action == "avoid" else None
    focus = ["G1_private0"]
    result = solve(path, mode=action, focus=focus, region=region, anchor=before["routes"])
    result = routing.validate_result(path, result, mode=action, seed=30)
    before["details"]["assignment"] = result["details"]["assignment"].copy()
    assert result["valid"] and result["objective"] < before["objective"]
    assert result["details"]["incumbent_paths"] == 1
    assert result["details"]["engine"] == "precision_repair"
    assert ai.learn("opt in", path, before, action, result, focus=focus, region=region)["updated"]
    proposal = ai.analyze(path, before, focus=focus, region=region)
    assert proposal["learned"] and proposal["action"] == action and not proposal["verified"]


def test_incomplete_to_valid_requires_full_partition(attempts, tmp_path):
    path, before, after = attempts
    before.update(valid=False, objective=None, routes=[], missing=["G1_private0"])
    before.pop("objective_pair")
    after["details"]["incumbent_paths"] = 0
    before["details"]["starting_route_sha"] = after["details"]["starting_route_sha"] = digest([])
    ai = Recovery(tmp_path / "state")
    for wrong in ([], ["G1_private0", "G1_private0"], ["G1_other"]):
        assert not ai.learn("id", path, dict(before, missing=wrong), "fixed", after)["updated"]
    assert ai.learn("id", path, before, "fixed", after)["updated"]
    assert ai.analyze(path, before)["action"] == "fixed"


@pytest.mark.parametrize("fault", ["proof", "worse", "tie", "fake_cost", "fake_start", "invalid_path",
                                   "signature", "assignment", "seed", "different_start", "mode",
                                   "unverified", "automatic", "fake_pair", "region",
                                   "both_digests", "engine", "incumbent"])
def test_untrusted_or_nonimproving_is_not_a_teacher(attempts, tmp_path, fault):
    path, prior, result = attempts
    ai = Recovery(tmp_path / "state")
    if fault == "proof":
        prior["proof"] = {"verified": True}
    if fault == "worse":
        prior["routes"], result["routes"] = result["routes"], prior["routes"]
        for record in (prior, result):
            record.update(routing.audit(path, record["routes"]))
            record["details"]["starting_route_sha"] = digest(prior["routes"])
    if fault == "tie":
        result.update(routing.audit(path, prior["routes"]), routes=prior["routes"])
    if fault == "fake_cost":
        result["objective"] -= 10
    if fault == "fake_start":
        prior["objective_pair"][0] += 1
    if fault == "invalid_path":
        result["routes"][0]["m4"][-1] = [0, 0]
    if fault == "signature":
        result["details"]["signature"] = "c"*64
    if fault == "assignment":
        result["details"]["assignment"]["digest"] = "c"*64
    if fault == "both_digests":
        for record in (prior, result):
            record["details"]["assignment"]["digest"] = "c"*64
    if fault == "engine":
        result["details"]["engine"] = "old"
    if fault == "incumbent":
        result["details"]["incumbent_paths"] = 0
    if fault == "seed":
        result["details"]["seed"] = 66
    if fault == "different_start":
        for record in (prior, result):
            record["details"]["starting_route_sha"] = "c"*64
    if fault == "mode":
        result["mode"] = "priority"
    if fault == "unverified":
        result["valid"] = False
    if fault == "automatic":
        prior["failure"] = "physical"
    if fault == "fake_pair":
        result["objective_pair"][0] += 1
    region = [4, 8, 40, 48] if fault == "region" else None
    assert not ai.learn("event", path, prior, "fixed", result, region=region)["updated"]
    assert ai.status()["revision"] == 0 and not ai.db.exists()


def test_broken_local_store_keeps_solver_available(attempts, tmp_path):
    path, before, after = attempts
    ai = Recovery(tmp_path)
    ai.db.write_bytes(b"invalid sqlite file")
    assert not ai.status()["available"]
    assert ai.analyze(path, before)["action"] == "alternate"
    assert not ai.learn("event", path, before, "fixed", after)["updated"]
    assert ai.db.read_bytes() == b"invalid sqlite file"

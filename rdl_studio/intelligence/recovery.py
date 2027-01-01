"""Post-attempt diagnostics and consented, case-based repair learning.

The GPU worker imports this module without the solver stack. No project or
model is opened on import. Only learn() writes state. The caller must invoke
it solely for an opted-in corrective experiment.
"""

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3


_EXPERT = ("priority", "fixed", "avoid", "reassign", "alternate")
_GUARD = {"missing_plan": "narrow", "triple": "swap", "physical": "priority"}
_ACTIONS = {
    "priority": "C4를 고정하고 막히거나 우회한 전선부터 다시 연결합니다.",
    "fixed": "기존 C4를 유지하고 배선 순서를 조정합니다.",
    "avoid": "표시 영역의 통과 비용을 높여 우회 경로를 탐색합니다.",
    "reassign": "막힌 전선 주변의 C4를 다시 배정하고 경로를 계산합니다.",
    "alternate": "주변의 다른 C4 후보와 경로를 함께 비교합니다.",
    "narrow": "길이 구간을 좁히고 빠진 C4 후보를 보충해 초기 배정을 다시 시도합니다.",
    "swap": "같은 그룹에 교환 가능한 두 전선이 있으면 C4를 맞바꿔 다시 배선합니다.",
}

# A check is an investigation to try, never an assertion of causality.
_CHECKS = {
    "priority": "배선 순서를 바꾸면 미연결이나 우회가 줄어드는지 확인합니다.",
    "fixed": "단자를 그대로 둔 채 경로를 줄일 수 있는지 확인합니다.",
    "avoid": "표시 영역을 덜 지나면서도 간격과 길이 제한을 지킬 수 있는지 확인합니다.",
    "reassign": "주변 단자 배정을 바꾸면 연결 가능한 전선이 늘거나 비용이 낮아지는지 확인합니다.",
    "alternate": "다른 단자까지 살펴 현재보다 짧은 경로가 있는지 확인합니다.",
    "assignment": "모든 전선에 서로 다른 C4를 배정할 수 있는지 먼저 확인합니다.",
    "density": "C4 배정이 3×3 구역당 최대 6개 조건을 지키는지 먼저 확인합니다.",
    "budget": "교환 전후 두 전선의 목표 길이 합계가 같은지 확인합니다.",
    "nested": "교환 뒤에도 같은 세 전선이 안쪽으로 겹치는지 확인합니다.",
    "spacing": "배선과 비아 사이의 간격을 확인합니다.",
    "skew": "길이를 바꿔도 그룹별 편차가 허용 범위 안인지 확인합니다.",
}
_PROMPT = """반도체 4층 배선의 실제 시도 기록에서 다음에 확인할 점을 고르세요.
먼저 미연결을 해소하고 설계 제약을 지킵니다. 이미 완성됐다면 총길이와 꺾임 비용을 살핍니다.
미연결과 시간 초과만으로 불가능을 단정할 수 없습니다. 제시한 항목 중 한 글자만 답하세요."""


def infer_recovery(logits, packet):
    """Constrained Qwen inference. No caller-supplied text or route data."""
    options = packet["checks"]
    if not 2 <= len(options) <= 6 or len(set(options)) != len(options):
        return {}
    rows = [f"{key} {int(value)}" for key, value in packet["counts"].items()
            if key in _COUNT_LABELS and type(value) is int and 0 <= value < 2**31]
    menu = [letter + " " + _CHECKS[name] for letter, name in zip("ABCDEF", options)]
    question = "\n".join([_STAGES[packet["stage"]], *rows, *menu])
    scores = logits(_PROMPT, question, len(options))
    if len(scores) != len(options) or not all(map(math.isfinite, scores)):
        return {}
    best = max(scores)
    if scores.count(best) != 1:
        return {}
    return {"check": options[scores.index(best)]}


_STAGES = {
    "missing_plan": "초기 C4 배정표를 얻지 못했습니다. 배정이 불가능하다는 뜻은 아닙니다.",
    "triple": "현재 C4와 길이를 고정하면 세 전선을 층마다 직선 한 구간으로 동시에 놓을 수 없습니다.",
    "physical": "초기 배정은 있지만 목표 길이를 지킨 완성 경로를 찾지 못했습니다.",
    "complete": "현재 배선은 검산을 통과했습니다. 비용을 더 줄일 수 있는지 살펴봅니다.",
    "incomplete": "현재 시도에서 모든 전선을 연결하지 못했습니다.",
    "rejected": "경로가 최종 검산을 통과하지 못했습니다.",
    "unavailable": "기존 배선의 세부 기록이 없어 제안의 효과를 아직 판단할 수 없습니다.",
}
_COUNT_LABELS = {
    "전선 수": "nets", "C4 후보 수": "pads", "미연결 수": "missing",
    "선택한 전선 수": "focus", "표시 영역 유무": "region", "길이 편차 제한 그룹 수": "groups",
    "두 번 이상 막힌 전선 수": "repeated", "꺾임 수": "bends",
    "두 끝점 간 최단거리보다 긴 전선 수": "detours", "세 전선 충돌 기록 수": "triples",
    "시간 제한 도달 여부": "timeout", "기록된 원본 배선 호출 수": "raw_calls",
}


def _digest(obj, *, canonical=False):
    # Noncanonical form matches storage.projects.digest without importing a DB.
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                      sort_keys=canonical)
    return hashlib.sha256(data.encode()).hexdigest()


def _require(test):
    if not test:
        raise ValueError("실험의 기판, 시작 경로, 조치와 검산 기록을 확인해 주세요.")


def _selection(case, focus, region):
    _require(isinstance(focus, (tuple, list)) and all(name in case.term for name in focus))
    if region is not None:
        _require(isinstance(region, (tuple, list)) and len(region) == 4
                 and all(type(x) in (int, float) and math.isfinite(x) for x in region))
        x1, x2 = sorted((region[0], region[2]))
        y1, y2 = sorted((region[1], region[3]))
        _require(0 <= x1 <= x2 <= case.width and 0 <= y1 <= y2 <= case.height)
        region = [int(x1), int(y1), math.ceil(x2), math.ceil(y2)]
    return sorted(set(focus)), region


def _triple_count(case, hits):
    """Only a detector record can enable swap. Never parse a chat claim."""
    if isinstance(hits, dict):
        hits = hits.get("hits", [hits])
    if not isinstance(hits, list):
        return 0
    count = 0
    targets, pads = list(case.term.values()), set(case.c4)
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        ids = hit.get("outside_to_inside")
        ticks = hit.get("exact_axial_ticks")
        if (isinstance(ids, list) and len(ids) == 3
                and all(type(i) is int and 0 <= i < len(case.term) for i in ids)
                and len(set(ids)) == 3 and hit.get("axis") in ("x", "y")
                and hit.get("exact_diagonal_ticks") == 8 and hit.get("in_layer_bends", 0) == 0
                and isinstance(ticks, list) and len(ticks) == 3
                and all(type(x) is int and x >= 0 for x in ticks)):
            # Reconstruct the endpoints from the detector's exact integer
            # ticks. A plausible-looking list of three IDs is insufficient.
            axis = "xy".index(hit["axis"])
            direction = hit.get("direction")
            transverse = hit.get("transverse_um")
            if (type(direction) is not int or direction not in (-1, 1)
                    or not isinstance(transverse, list) or len(transverse) != 2
                    or not all(type(v) is int for v in transverse)
                    or abs(transverse[0] - transverse[1]) != 8):
                continue
            end = [direction * targets[i][axis] for i in ids]
            start = [v - 4*(a + 8) for v, a in zip(end, ticks)]
            sites = [(direction*x, transverse[0]) if axis == 0 else (transverse[0], direction*x)
                     for x in start]
            if (start[0] < start[1] < start[2] < end[2] < end[1] < end[0]
                    and all(targets[i][1-axis] == transverse[1] for i in ids)
                    and all(p in pads for p in sites)):
                count += 1
    return count


def _observe(case, before, focus, region, *, checked=False):
    """A bounded summary of the *current* attempt, shared by inference and learning."""
    import routing

    details = before.get("details") or {}
    _require(details.get("signature", case.signature) == case.signature)
    stage = before.get("failure")
    missing = before.get("missing")
    if missing is not None:
        _require(type(missing) is list and len(set(missing)) == len(missing)
                 and all(n in case.term for n in missing))
    if stage is None and not before.get("routes") and not missing:
        stage = "unavailable"
    elif stage is None:
        stage = "complete" if before.get("valid") is True else "incomplete" if missing else "rejected"
    else:
        _require(stage in _GUARD and not before.get("valid"))
    triples = _triple_count(case, details.get("triple")) if stage == "triple" else 0
    _require(stage != "triple" or triples > 0)
    failures = details.get("trial_failures") or {}
    repeated = sum(type(v) is int and v >= 2 and n in case.term for n, v in failures.items())
    bends = detours = None
    if stage == "complete":
        _require(not missing)
        if not checked:
            from routing.input_validation import verify_case

            # A conversation or an uploaded JSON flag cannot establish legality.
            current = verify_case(case, before["routes"])
            _require(current["objective_pair"] == before.get("objective_pair", current["objective_pair"]))
        bends = detours = 0
        for row in before["routes"]:
            a, b, _, turns = routing.parts(row)
            x, y = sorted(abs(u-v) for u, v in zip(row["m1"][0], row["m4"][-1]))
            detours += routing.Length(y-x, x) < routing.Length(a-25*turns, b)
            bends += turns
    calls = details.get("raw_calls")
    return dict(stage=stage, nets=len(case.term), pads=len(case.c4), groups=len(case.sigma),
                timeout=int(details["timeout"]) if type(details.get("timeout")) is bool else None,
                raw_calls=calls if type(calls) is int and 0 < calls < 2**31 else None,
                missing=len(missing) if missing or stage == "complete" else None, focus=len(focus),
                region=int(region is not None), repeated=repeated, triples=triples,
                bends=bends, detours=detours)


def _context(obs):
    """Bucket comparable situations without storing IDs, paths or coordinates."""
    size = "s" if obs["nets"] < 300 else "m" if obs["nets"] < 750 else "l"
    return _digest([obs["stage"], size, bool(obs["groups"]), bool(obs["focus"]),
                    obs["region"], bool(obs["repeated"]), bool(obs["detours"]),
                    bool(obs["bends"]), (obs["missing"] or 0) > 1])


def _menu(obs, allowed):
    mandatory = _GUARD.get(obs["stage"])
    if allowed is None:
        allowed = (mandatory,) if mandatory else _EXPERT
    _require(isinstance(allowed, (tuple, list)) and all(x in _ACTIONS for x in allowed))
    if mandatory:
        _require(mandatory in allowed)
        checks = {"narrow": ["assignment", "density"], "swap": ["nested", "budget"],
                  "priority": ["priority", "spacing"]}[mandatory]
        if obs["groups"] and mandatory == "priority":
            checks.append("skew")
        return [mandatory], checks
    # Region avoidance is meaningful only for an actual, bounded selection.
    legal = [x for x in _EXPERT if x in allowed and (x != "avoid" or obs["region"])]
    _require(legal)
    checks = legal.copy()
    if len(checks) == 1:
        checks.append("skew" if obs["groups"] else "spacing")
    return legal, checks


def _reason(obs):
    text = _STAGES[obs["stage"]]
    if obs["timeout"]:
        text += " 탐색 시간 제한에 도달해 남은 후보의 가능성은 확인하지 못했습니다."
    if obs["raw_calls"]:
        text += f" 원본 배선 호출은 {obs['raw_calls']:,}회로 기록됐습니다."
    if obs["missing"]:
        text += f" {obs['nets']:,}개 중 {obs['missing']:,}개가 미연결입니다."
    if obs["repeated"]:
        text += f" 탐색 중 두 번 이상 막힌 전선은 {obs['repeated']:,}개입니다."
    if obs["stage"] == "complete":
        text += (f" 양 끝점 사이의 격자 최단거리보다 긴 전선은 {obs['detours']:,}개이고"
                 f" 전체 꺾임은 {obs['bends']:,}개입니다.")
    elif obs["stage"] == "triple":
        text += " 단자나 목표 길이를 바꾼 경우는 별도로 확인해야 합니다."
    return text


class Recovery:
    """Select a permitted next check and recall verified, opted-in repairs."""

    def __init__(self, state_dir, qwen=None):
        self.db = Path(state_dir).resolve() / "recovery-v1.sqlite3"
        self.qwen = qwen

    def _lookup(self, context=None):
        status = dict(revision=0, samples=0, boards=0, contexts=0, available=True)
        try:
            if not self.db.is_file():
                return status, {}
            with closing(sqlite3.connect(self.db.as_uri() + "?mode=ro", uri=True, timeout=0.4)) as db:
                count, boards, groups = db.execute(
                    "SELECT count(*),count(DISTINCT board),count(DISTINCT context) FROM repairs"
                ).fetchone()
                status.update(revision=count, samples=count, boards=boards, contexts=groups)
                if context is None:
                    return status, {}
                counts = dict(db.execute(
                    "SELECT action,count(DISTINCT board) FROM repairs WHERE context=? GROUP BY action",
                    (context,),
                ))
                return status, counts
        except (sqlite3.Error, OSError):
            status["available"] = False
            return status, {}

    def status(self):
        return self._lookup()[0]

    def analyze(self, problem_dir, failed, *, allowed=None, focus=(), region=None):
        import routing

        case = routing.load_case(problem_dir)
        focus, region = _selection(case, focus, region)
        obs = _observe(case, failed, focus, region)
        legal, checks = _menu(obs, allowed)
        forced = obs["stage"] in _GUARD
        state, counts = self._lookup(None if forced else _context(obs))
        packet = dict(stage=obs["stage"], checks=checks,
                      counts={key: obs[name] for key, name in _COUNT_LABELS.items()
                              if obs[name] is not None})
        check = None
        if self.qwen is not None:
            try:
                proposal = self.qwen.infer({"recovery": packet})
                if type(proposal) is dict and proposal.get("check") in checks:
                    check = proposal["check"]
            except Exception:
                # An unavailable local model cannot interrupt a verified solver.
                pass
        qwen_used = check is not None
        preferred = ("avoid" if region is not None else "priority" if obs["missing"] or obs["repeated"]
                     else "fixed" if focus else "alternate")
        default = preferred if preferred in legal else legal[0]
        action = check if check in legal else default
        # One board contributes at most one vote per correction. Counts are
        # examples of observed improvements, never estimated success rates.
        support = {a: counts.get(a, 0) for a in legal}
        best = max(support.values())
        candidates = [a for a in legal if support[a] == best]
        learned = bool(best and len(candidates) == 1)
        if learned:
            action = candidates[0]
        source = "memory" if learned else "qwen" if qwen_used else "rules"
        reason = _reason(obs)
        message = reason
        if learned:
            message += f" 비슷한 조건의 기판 {best}개에서 검산으로 개선을 확인한 조치입니다."
        message += " " + _ACTIONS[action]
        if qwen_used and (check == action or check not in _EXPERT):
            message += " Qwen은 " + _CHECKS[check].removesuffix("확인합니다.") + "확인하자고 제안했습니다."
        if isinstance(failed.get("proof"), dict) and failed["proof"].get("verified"):
            message += " 전역 최적성 증명이 있어 기존 배선을 유지하고 이 비교를 학습에서 제외합니다."
        else:
            message += " 이번 제안의 효과는 실행 후 검산해야 알 수 있습니다."
        return dict(reason=reason, message=message, action=action, evidence=obs,
                    source=source, learned=learned, revision=state["revision"],
                    qwen=qwen_used, check=check, verified=False, support=support)

    def learn(self, event_id, problem_dir, failed, action, result, *, focus=None, region=None):
        """The only write path. Call for a consented manual experiment only."""
        if not isinstance(failed, dict) or failed.get("proof") or action not in _EXPERT or failed.get("failure"):
            return self._skip("자동 복구와 최적성 증명이 있는 배선은 학습에서 제외했습니다.")
        try:
            _require(isinstance(event_id, str) and 0 < len(event_id.strip()) <= 512)
            item = _verified(problem_dir, failed, action, result, focus, region)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError,
                AssertionError, ArithmeticError, OSError):
            return self._skip("시작 조건이나 배선 검산을 확인할 수 없어 학습에서 제외했습니다.")
        if item is None:
            return self._skip("유효한 완성 또는 비용 개선이 확인되지 않아 학습에서 제외했습니다.")
        try:
            self.db.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.db, timeout=2)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE IF NOT EXISTS repairs (
                    event TEXT PRIMARY KEY, trial TEXT NOT NULL UNIQUE,
                    board TEXT NOT NULL, context TEXT NOT NULL, action TEXT NOT NULL,
                    gain_type TEXT NOT NULL, checked_route TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS context_idx ON repairs(context,action,board)")
                changed = db.execute(
                    "INSERT OR IGNORE INTO repairs VALUES (?,?,?,?,?,?,?)",
                    (_digest(event_id), *item),
                ).rowcount == 1
                revision = db.execute("SELECT count(*) FROM repairs").fetchone()[0]
        except (sqlite3.Error, OSError):
            return self._skip("학습 기록을 저장할 수 없어 검산한 배선만 유지했습니다.")
        return dict(updated=changed, revision=revision,
                    reason="검산한 개선 사례를 다음 제안에 반영합니다." if changed
                    else "이미 기록한 실험이라 중복으로 반영하지 않았습니다.")

    def _skip(self, reason):
        return dict(updated=False, revision=self.status()["revision"], reason=reason)


def _verified(problem_dir, before, action, result, focus, region):
    """Rebuild both scores and bind the action to the actual starting route."""
    import routing
    from routing.solver_contract import _check_partial

    case = routing.load_case(problem_dir)
    start = _digest(before["routes"])
    seed = before["details"]["seed"]
    assignment = before["details"]["assignment"]["digest"]
    _require(type(seed) is int and re.fullmatch(r"[0-9a-f]{64}", assignment))
    for attempt in (before, result):
        detail = attempt["details"]
        _require(detail["signature"] == case.signature and detail["seed"] == seed
                 and detail["assignment"]["digest"] == assignment
                 and detail["starting_route_sha"] == start)
    _require(type(before["calls"]) is int and before["calls"] == 0
             and type(before["valid"]) is bool and not result.get("proof"))
    if not result["valid"]:
        return None
    after = routing.validate_result(problem_dir, result, mode=action, seed=seed)
    _require(after["valid"] and after["objective_pair"] == result["objective_pair"]
             and after["details"]["engine"] == "precision_repair"
             and after["details"]["incumbent_paths"] == (len(case.term) if before["valid"] else 0))
    actual_region = after["details"].get("soft_region")
    focus, region = _selection(case, after["focus"] if focus is None else focus,
                               actual_region if region is None else region)
    _require(set(focus) == set(after["focus"]) and region == actual_region
             and (action != "avoid" or region is not None))
    if before["valid"]:
        from precision.primary.intervene import assignment_digest
        from routing.path_metrics import cost

        _require(not before["missing"])
        prior = routing.audit(problem_dir, before["routes"])
        _require(prior["objective_pair"] == before["objective_pair"]
                 and prior["objective"] == before["objective"])
        if not routing.Length(*after["objective_pair"]) < routing.Length(*prior["objective_pair"]):
            return None
        start_by_net = {row["netname"]: row for row in before["routes"]}
        plan = dict(site=[start_by_net[n]["m1"][0] for n in case.term],
                    cost=[cost(start_by_net[n]) for n in case.term])
        _require(assignment_digest(plan) == assignment)
        if action in ("priority", "fixed", "avoid"):
            def sites(routes):
                return {r["netname"]: r["m1"][0] for r in routes}
            _require(sites(before["routes"]) == sites(after["routes"]))
        gain = "lower_cost"
    else:
        _require(before["missing"] and before["objective"] is None and before.get("objective_pair") is None)
        names = [r["netname"] for r in before["routes"]] + before["missing"]
        _require(len(names) == len(case.term) and set(names) == set(case.term))
        _check_partial(case, before["routes"])
        gain = "complete"
    _require(case.signature == routing.load_case(problem_dir).signature)
    obs = _observe(case, before, focus, region, checked=True)
    # Renaming nets or sorting the same CSV again cannot add supporting boards.
    groups = {}
    for name, point in case.term.items():
        groups.setdefault(name.split("_")[0], []).append(point)
    group_key = sorted((sorted(points), case.sigma.get(group)) for group, points in groups.items())
    board = _digest([case.width, case.height, sorted(case.micro), sorted(case.c4), group_key,
                     case.cfg["routing"]["rho"]], canonical=True)
    original = sorted((case.term[row["netname"]], [row[k] for k in ("m1", "m2", "m3", "m4")])
                      for row in before["routes"])
    trial = _digest([board, original, action, sorted(case.term[n] for n in focus), region])
    return (trial, board, _context(obs), action, gain,
            _digest(after["routes"], canonical=True))

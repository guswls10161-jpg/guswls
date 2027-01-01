"""Validate solver reports at the service boundary before showing or learning from them."""
import math
import re

from .exact_geometry import LAYERS, point
from .input_validation import load_case, require, verify_case

MODES = ("baseline", "fixed", "priority", "reassign", "alternate", "avoid")


def _metric(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _check_partial(case, routes):
    # Partial traces are viewable but have neither a feasible objective nor a proof.
    total = 0
    for route in routes:
        for layer in LAYERS:
            pts = route[layer]
            require(type(pts) is list and 2 <= len(pts) <= 100, "미완성 경로점 개수 오류")
            total += len(pts)
            require(total <= 64000, "미완성 경로점 상한 초과")
            for p in pts:
                point(p, case.width, case.height)


def validate_result(problem_dir, result, *, mode=None, seed=None):
    """Check one solver response and return a verified copy. Reject mismatches with ValueError.

    A partial result is a diagnostic sample only. Valid solutions are checked by both
    geometry implementations, replacing solver-reported cost and constraint summaries.
    """
    case = load_case(problem_dir)
    try:
        require(type(result) is dict, "배선기 결과가 JSON 객체여야 합니다.")
        require(result["mode"] in MODES and (mode is None or result["mode"] == mode),
                "배선기가 다른 전략을 반환했습니다.")
        details = result["details"]
        require(details["signature"] == case.signature, "배선기가 다른 기판의 결과를 반환했습니다.")
        require(type(details["seed"]) is int and 0 <= details["seed"] < 2**32
                and (seed is None or details["seed"] == seed), "배선기 시드 불일치")
        assignment = details["assignment"]
        require(re.fullmatch(r"[0-9a-f]{64}", assignment["digest"])
                and isinstance(assignment["source"], str) and assignment["source"].strip(),
                "초기 단자 배정 출처 또는 해시 누락")
        require(type(result["valid"]) is bool, "배선 성공 여부는 참 또는 거짓이어야 합니다.")
        require(type(result["calls"]) is int and result["calls"] > 0, "배선기 호출 횟수 오류")
        require(_metric(result["seconds"]) and _metric(result["length"])
                and type(result["bends"]) is int and result["bends"] >= 0, "배선 측정값 오류")
        require(type(result["focus"]) is list and all(n in case.term for n in result["focus"]),
                "표시한 전선 이름 오류")
        routes, missing = result["routes"], result["missing"]
        require(type(routes) is list and type(missing) is list, "경로와 미연결 전선 목록이 필요합니다.")
        names = [row["netname"] for row in routes] + missing
        require(len(names) == len(case.term) and set(names) == set(case.term),
                "경로와 미연결 목록이 전체 전선과 일치하지 않습니다.")
        checked = result.copy()
        # A solver can propose a route, but only the application can bind it to a proof.
        checked.pop("proof", None)
        if result["valid"]:
            require(not missing and _metric(result["objective"]), "유효한 배선의 비용 또는 연결 상태 오류")
            verified = verify_case(case, routes)
            require(abs(verified["objective"] - result["objective"]) < 1e-4
                    and abs(verified["length"] - result["length"]) < 1e-4
                    and verified["bends"] == result["bends"], "배선 측정값과 검산 결과가 다릅니다.")
            checked.update(verified)
        else:
            require(result["objective"] is None, "미완성 배선의 목적함수는 null이어야 합니다.")
            _check_partial(case, routes)
            checked.pop("objective_pair", None)
            checked["checks"] = ["미연결 전선으로 전체 검산 보류" if missing else "최종 검산 실패"]
        return checked
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError("배선기 응답 형식 오류. routing/README.md의 입출력 항목을 확인하세요.") from exc

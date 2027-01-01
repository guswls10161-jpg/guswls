"""Bind a freshly replayed proof to its own independently checked web result.

The project's existing JSON can display its archived proof indefinitely. No
file with a known solution, cost or proof is needed to make a new project.
"""

import hashlib
import json
import math

import routing


def _digest(routes):
    payload = json.dumps(routes, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def checked(path, result, signature):
    """Recheck geometry/identity here. The proof search and replay are in the gateway."""
    if not result.get("valid") or result.get("missing"):
        raise ValueError("정밀 배선이 미완성입니다.")
    audit = routing.audit(path, result["routes"])
    if not audit["valid"] or list(audit["objective_pair"]) != list(result["objective_pair"]):
        raise ValueError("정밀 배선의 비용을 재현하지 못했습니다.")
    data = {**result, **audit}
    proof = data.pop("proof", None)
    if proof is not None:
        if not (
            proof.get("verified") is True
            and proof.get("archived") is False
            and proof.get("gap") == 0
            and proof.get("unresolved") == 0
            and proof.get("signature") == signature
            and proof.get("route_sha") == _digest(data["routes"])
            and proof.get("exact_pair") == audit["objective_pair"]
            and all(math.isclose(proof[k], audit["objective"], rel_tol=0, abs_tol=1e-7)
                    for k in ("lower_bound", "objective"))
        ):
            raise ValueError("정밀 배선과 증명 기록이 일치하지 않습니다.")
        # The integer pair is authoritative. Avoid a one-ULP difference in
        # the two display values from decimal versus double evaluation.
        data["proof"] = dict(proof, lower_bound=audit["objective"], objective=audit["objective"])
    return data

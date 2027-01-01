"""Use exact arithmetic to compare feasible solutions. Keep full paths out of API lists."""

import routing
from routing import Length


def imported(path, routes, mode):
    res = routing.audit(path, routes)
    return dict(
        res,
        mode=mode,
        routes=routes,
        focus=[],
        missing=[],
        calls=0,
        seconds=0,
        details={},
    )


def summary(res):
    if not res:
        return None
    return {k: v for k, v in res.items() if k not in ("routes", "focus", "details")}


def mini(c):
    doc = {**c, "best": summary(c["best"]), "reference": summary(c["reference"])}
    doc["experiments"] = [
        dict(x, results=[summary(r) for r in x["results"]]) for x in c["experiments"]
    ]
    if c.get("proposal"):
        doc["proposal"] = {k: v for k, v in c["proposal"].items() if k != "advice"}
    return doc


def better(r):
    # Compare verified integer coefficients directly. This also avoids
    # accepting tiny improvements below an archived global lower bound.
    return (0, Length(*r["objective_pair"])) if r["valid"] else (1, len(r["missing"]))

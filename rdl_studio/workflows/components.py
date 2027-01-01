"""Construct the configured assistant once per application process."""

from storage.projects import BASE
from config.plugins import build_advisor

advisor = build_advisor(BASE / "policy")
MODES = {
    "baseline": "기준 배선",
    "priority": "막힌 전선 우선",
    "fixed": "C4 고정",
    "reassign": "C4 재배정",
    "alternate": "대체 단자 탐색",
    "avoid": "영역 우회",
}
SEED = 30

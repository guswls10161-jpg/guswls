"""Normalize user text, parse explicit routing instructions, resolve wires and regions."""

import re
import unicodedata
import numpy as np


def _clean(s, limit):
    return (
        unicodedata.normalize("NFC", str(s))
        .replace("<|", "〈")
        .replace("|>", "〉")[:limit]
        .strip()
    )


def _resolve_ids(message, selected, names):
    """Only exact known net IDs (and unique numeric aliases) can reach routing."""
    lookup = {name.upper(): name for name in names}
    aliases = {}
    for name in names:
        group, ident = name.split("_", 1)
        if ident.isdigit():
            key = (group, int(ident))
            aliases[key] = None if key in aliases else name
    valid, unknown = set(), set()
    for ident in selected:
        if ident in names:
            valid.add(ident)
        else:
            unknown.add(str(ident)[:30])
    for m in re.finditer(
        r"(?<![A-Za-z0-9])(G[0-9]{1,3})[_-]([A-Za-z0-9_-]{1,24})(?![A-Za-z0-9_-])",
        message,
        re.I,
    ):
        g, raw = m[1].upper(), m[2]
        exact = lookup.get(g + "_" + raw.upper())
        if not exact and raw.isdigit():
            exact = aliases.get((g, int(raw)))
        if exact:
            valid.add(exact)
        else:
            unknown.add(m[0])
    return sorted(valid), sorted(unknown)


def _parse(message):
    compact = re.sub(r"\s+", "", message.lower())
    explicit = re.search(
        r"(해줘|해봐|해주세요|돌려|시도|실행|부탁|우선해|연결해|배선해|해볼래|실험해|테스트해|해보자|진행|비교해|해보셈|시뮬레이션)",
        compact,
    )
    question = re.search(
        r"(무엇|뭘|뭐|어디|왜|몇개|어떻게|어떤|설명|알려|추천|분석|작동원리|궁금|어때|어떨|하는지|맞아|되는지|될까|좋을까|[?])",
        compact,
    )
    negated = re.search(
        r"(실행|실험|배선|학습|계산|테스트|진행|시도)(은|을|은아직|은일단)?(하지|말|없이|금지|보류|중지|하지마)",
        compact,
    )
    if negated or (question and not explicit) or not compact:
        return "chat", None
    action = None
    protected = re.search(
        r"(고정|유지|그대로|바꾸지|재배정하지|건드리지|변경하지|fixed)", compact
    )
    if re.search(
        r"(피해|우회해|우회시|우회하|영역우회|안지나|지나지|회피|혼잡비용|avoid|우회$)",
        compact,
    ):
        action = "avoid"
    elif not protected and re.search(
        r"(여러|후보|대안|대체|동시|함께|공동|alternate)", compact
    ):
        action = "alternate"
    elif not protected and re.search(
        r"(재배정|재할당|재배치|바꿔|바꾸|변경|다시배정|reassign)", compact
    ):
        action = "reassign"
    elif re.search(r"(막힌|막히|막혔|실패|끊긴|충돌|미연결|안된|우회가큰|priority)", compact):
        action = "priority"
    elif protected or re.search(
        r"(표시|선택|영역|지정|우선|먼저|전선부터|여기부터|이것부터|[0-9]부터)", compact
    ):
        action = "fixed"
    elif re.search(
        r"(다시배선|재배선|재시도|줄여|개선해|최적화해|검증해|실험해|비교해|배선해)",
        compact,
    ):
        action = "priority"
    # A question about what would happen does not authorize a new experiment.
    if re.search(
        r"(가정|하면|추천|비교|설명|알려|결과|가르쳐|차이)", compact
    ) and not re.search(r"(직접|실제로|실행해|실험해|배선해|돌려|진행해|테스트해|검증해)", compact):
        if question or re.search(r"(차이|설명|알려|추천|결과)", compact):
            return "chat", None
    if action and (explicit or protected or not question):
        return "run", action
    return None, None


def _bounds(board, indices):
    xy = board.coords[indices]
    lo = np.maximum(xy.min(0) - 48, 0)
    hi = np.minimum(xy.max(0) + 48, [board.width, board.height])
    return np.r_[lo, hi].tolist()


def _text_box(board, message):
    """Disclosed board-relative geometry for chat-only proposals. Y increases upward."""
    msg = re.sub(r"\s+", "", message)
    left = re.search("왼쪽|좌측|좌상단|좌하단", msg)
    right = re.search("오른쪽|우측|우상단|우하단", msg)
    top = re.search("상단|위쪽|쪽위(?!로)", msg)
    bottom = re.search("하단|아래쪽|쪽아래(?!로)", msg)
    w, h = board.width, board.height
    if (left and right) or (top and bottom):
        return None
    if any((left, right, top, bottom)):
        return [
            w // 2 if right else 0,
            h // 2 if top else 0,
            w // 2 if left else w,
            h // 2 if bottom else h,
        ]
    if re.search(r"(가운데|중앙)(부분|구역|영역|쪽|혼잡|전선|의|을|에|부터)", msg):
        return [w // 3, h // 3, 2 * w // 3, 2 * h // 3]
    return None

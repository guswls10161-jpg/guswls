"""Upload boundary. Only canonical problem fields cross into the solver."""

import csv
import json
import math
import zipfile
import zlib
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from shapely.geometry import LineString, Point, box
from shapely.prepared import prep

M = 1024**2
PNG = {".png", ".webp", ".jpg", ".jpeg"}
Image.MAX_IMAGE_PIXELS = 20_000_000
LAYERS = ["m1", "m2", "m3", "m4"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_text(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp949")


def expand(parts):
    out = []
    total = 0
    for filename, raw in parts:
        if filename.lower().endswith(".zip"):
            with zipfile.ZipFile(BytesIO(raw)) as z:
                files = [
                    i
                    for i in z.infolist()
                    if not i.is_dir() and not i.filename.startswith("__MACOSX/")
                ]
                check(
                    len(files) <= 24 and sum(i.file_size for i in files) <= 22 * M,
                    "ZIP은 한 문제씩, 압축 해제 후 22MB 이내로 올려주세요.",
                )
                for i in files:
                    name = Path(i.filename).name
                    if Path(name).suffix.lower() in (".yaml", ".yml", ".csv", ".json"):
                        check(
                            i.compress_type
                            in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                            and not (i.flag_bits & 1),
                            "ZIP은 암호가 없는 일반 저장 또는 Deflate 압축을 사용해 주세요.",
                        )
                        check(
                            i.file_size <= 4 * M, "문제 파일은 각각 4MB까지 지원합니다."
                        )
                        total += i.file_size
                        check(
                            total <= 24 * M and len(out) < 14,
                            "첨부파일 전체 크기 또는 개수 초과",
                        )
                        try:
                            out.append((name, z.read(i)))
                        except (zlib.error, EOFError, OSError) as exc:
                            raise ValueError("손상된 ZIP입니다.") from exc
        else:
            total += len(raw)
            out.append((filename, raw))
    check(
        sum(len(b) for _, b in out) <= 24 * M and len(out) <= 14,
        "첨부 용량 또는 파일 개수를 줄여주세요.",
    )
    return out


def unique_fields(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "배선 JSON에 중복된 항목이 있습니다.")
    return obj


def split(parts):
    inputs, other, routes = {}, [], None
    for name, raw in expand(parts):
        ext = Path(name).suffix.lower()
        target = None
        if ext in [".yml", ".yaml"]:
            check(len(raw) <= 65536, "YAML은 64KB까지 가능합니다.")
            target = "input_board.yaml"
        elif ext == ".csv":
            check(len(raw) <= 4 * M, "CSV는 4MB 이내여야 합니다.")
            fields = next(csv.reader(StringIO(read_text(raw)), strict=True), [])
            header = set(fields)
            check(
                len(fields) == len(header) <= 32,
                "CSV 열 이름과 중복 여부를 확인해 주세요.",
            )
            if {"micro_x", "micro_y"} <= header:
                target = "micro_bump.csv"
            elif {"C4_x", "C4_y"} <= header:
                target = "C4_candidate.csv"
            else:
                check(
                    "netname" in header,
                    "의견용 CSV는 netname 열이 필요합니다. 문제 파일은 대회 양식의 CSV를 사용해 주세요.",
                )
        elif ext == ".json":
            check(
                len(raw) <= 4 * M and routes is None,
                "배선 결과 JSON 한 개만 올려주세요.",
            )
            routes = json.loads(read_text(raw), object_pairs_hook=unique_fields)
            check(
                type(routes) is list,
                "routing_result.json 형식의 경로 목록이 필요합니다.",
            )
            continue
        elif ext not in PNG:
            raise ValueError("JPG, PNG, WebP, CSV, YAML, JSON, ZIP만 지원합니다.")
        if target:
            check(
                target not in inputs,
                "같은 형식의 파일이 중복됐습니다. 한 문제씩 올려주세요.",
            )
            # Preserve the original UTF-8 bytes, including a BOM and exact
            # line endings, so the solver receipt binds the uploaded file.
            try:
                raw.decode("utf-8")
                inputs[target] = raw
            except UnicodeDecodeError:
                inputs[target] = raw.decode("cp949").encode("utf-8")
        else:
            other.append((name, raw))
    return inputs, other, routes


def bounds(mark, meta):
    if mark is None:
        return None
    check(
        isinstance(mark, dict)
        and set(mark) == {"kind", "points", "layers"}
        and mark.get("kind") in ("box", "brush", "net"),
        "표시 도구를 확인하세요.",
    )
    pts = mark.get("points")
    check(
        isinstance(pts, list)
        and 0 < len(pts) <= 6000
        and all(
            isinstance(p, list)
            and len(p) == 2
            and all(
                type(v) in (int, float) and -1e7 <= v <= 1e7 and math.isfinite(v)
                for v in p
            )
            for p in pts
        ),
        "좌표 값 오류",
    )
    check(
        isinstance(mark.get("layers"), list)
        and 1 <= len(mark["layers"]) <= len(LAYERS)
        and all(l in LAYERS for l in mark["layers"]),
        "레이어 오류",
    )
    x, y = zip(*pts)
    w, h = meta["width"], meta["height"]
    return [
        int(np.clip(v, 0, b))
        for v, b in zip([min(x), min(y), max(x), max(y)], [w, h, w, h])
    ]


def within(routes, meta, region):
    shape = prep(box(*region))
    ids = {
        r["netname"]
        for r in routes
        if any(shape.intersects(LineString(r[l])) for l in LAYERS)
    }
    ids.update(
        n["netname"] for n in meta["nets"] if shape.intersects(Point(n["x"], n["y"]))
    )
    return sorted(ids)


def image_info(raw, dest, meta, routes):
    # A flat map of the FULL board. Pictures and screenshots aren't registered by guessing.
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as p:
            check(
                p.width * p.height <= 20_000_000,
                "이미지는 2,000만 화소 이하로 올려주세요.",
            )
            im = ImageOps.exif_transpose(p).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ValueError("이미지를 읽을 수 없습니다.") from e
    w, h = meta["width"], meta["height"]
    iw, ih = im.size
    im.thumbnail((2400, 2400))
    im.info.clear()  # Do not propagate location, author or color-profile metadata.
    im.save(dest, format="PNG")
    data = {"kind": "image", "size": [iw, ih], "note": "참고 이미지 · 좌표 미적용"}
    if abs(iw / ih / (w / h) - 1) > 0.012 or min(iw, ih) < 70:
        return data
    pix = np.asarray(im)
    r, g, b = pix.transpose(2, 0, 1)
    y, x = np.where((r > 198) & (g < 78) & (b < 83))
    if len(x) < 25 or len(x) > 0.22 * r.size:
        return data
    region = [
        round(a)
        for a in (
            min(x) * w / im.width,
            h - max(y) * h / im.height,
            max(x) * w / im.width,
            h - min(y) * h / im.height,
        )
    ]
    names = within(routes, meta, region)
    if names:
        data.update(
            region=region,
            focus=names,
            note=f"빨간 표시의 외접 영역 · 전선 {len(names)}개 감지",
        )
    return data


def evidence(case, d, raw_files):
    links = []
    known = {n["netname"] for n in case["meta"]["nets"]}
    for i, (name, raw) in enumerate(raw_files):
        if name.lower().endswith(".csv"):
            check(len(raw) <= M, "의견 CSV는 1MB 이하로 올려주세요.")
            ids = {}
            for row_num, row in enumerate(
                csv.DictReader(StringIO(read_text(raw)), strict=True), 1
            ):
                net = row.get("netname", "")
                check(
                    row_num <= 3000 and net in known and None not in row,
                    "netname 열에 현재 배선도의 전선 이름을 최대 3,000행 입력해 주세요.",
                )
                ids[net] = None
            check(ids, "netname 열에 전선 이름을 넣어주세요.")
            ids = list(ids)
            ext = "csv"
            (d / f"{i}.csv").write_bytes(raw)
            info = {
                "kind": "nets",
                "focus": ids,
                "note": f"CSV에서 전선 {len(ids)}개 선택",
            }
        else:
            ext = "png"
            info = image_info(raw, d / f"{i}.png", case["meta"], case["best"]["routes"])
        links.append(dict(name=name[:100], file=f"{d.name}/{i}.{ext}", **info))
    return links


def map_png(case):
    m = case["meta"]
    w, h = m["width"], m["height"]
    sc = 2000 / max(w, h)
    im = Image.new("RGB", (round(w * sc), round(h * sc)), "#0b2139")
    draw = ImageDraw.Draw(im)
    for r in case["best"]["routes"]:
        for l, c in zip(LAYERS, ["#ffb655", "#4cd9ed", "#a78bfa", "#63e89d"]):
            draw.line(
                [(int(x * sc), int((h - y) * sc)) for x, y in r[l]],
                fill=c,
                width=max(1, round(sc * 4)),
            )
    buf = BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()

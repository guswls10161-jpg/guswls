"""End-to-end local HTTP tests with real CSVs, HiGHS, native router and learning.

Run from the distribution root with python -B -m pytest -q tests/test_workflows.py.
No network service, production database, GPU, or external uploads are required.
"""

import csv
import io
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import zipfile
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "small_1"
HEADERS = {"x-rdl": "studio", "origin": "http://testserver"}


@pytest.fixture(scope="module")
def api():
    scratch = ROOT / "runtime"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="service-qa-", dir=scratch) as temp:
        env = dict(
            RDL_DATA=temp,
            RDL_SAMPLE="0",
            RDL_PREHEAT="0",
            RDL_TRAIN="0",
            RDL_STORE_URL="",
            RDL_STORE_KEY="",
            RDL_CHECKPOINT_DIR=str(Path(temp) / "policy" / "continual"),
            RDL_QWEN_DIR="",
            RDL_HOSTS="testserver",
            RDL_TIMEOUT="240",
            PYTHONDONTWRITEBYTECODE="1",
            DATABASE_URL="sqlite:///" + Path(temp).as_posix() + "/http.sqlite3",
        )
        with patch.dict(os.environ, env):
            from api.app import app
            from storage.projects import BASE, DB

            # Never run assertions against an already-imported live studio.
            assert BASE == Path(temp).resolve()
            try:
                with TestClient(app, headers=HEADERS) as client:
                    assert (
                        client.get("/api/status").json()["advisor"]["qwen"]
                        == "disabled"
                    )
                    yield client
            finally:
                DB.dispose()


def case(cid):
    return f"/api/cases/{cid}"


def done(api, cid, expected="done"):
    until = time.monotonic() + 240
    while time.monotonic() < until:
        reply = api.get(case(cid))
        assert reply.status_code == 200, reply.text[:240]
        data = reply.json()
        if data["status"] in {"done", "error"}:
            assert data["status"] == expected, data["stage"]
            return data
        time.sleep(0.08)
    pytest.fail(f"Timed out waiting for {cid}")


def send(api, *, files=None, text="", cid="", focus=(), mark=None, expected="done"):
    response = api.post(
        "/api/messages",
        files=files,
        data=dict(
            text=text,
            cid=cid,
            name="동일 조건 비교",
            focus=json.dumps(focus),
            mark=json.dumps(mark),
        ),
    )
    assert response.status_code == 200, response.text[:240]
    return done(api, response.json()["id"], expected)


def upload():
    return [
        ("files", (p.name, p.read_bytes()))
        for p in sorted(SAMPLE.iterdir())
        if p.suffix in (".csv", ".yaml")
    ]


def post_comparison(api, doc, *, learn=True):
    cid = doc["id"]
    pid = doc["proposal"]["id"]
    path = f"{case(cid)}/compare/{pid}"
    assert api.post(path, params={"learn": learn}).status_code == 200
    # A second click cannot submit the same experiment while it is running.
    assert api.post(path).status_code == 409
    result = done(api, cid)
    assert api.post(path).status_code == 422
    assert not result["proposal"]
    return result


def test_file_upload_through_real_comparison_and_feedback(api):
    doc = send(api, files=upload())
    cid = doc["id"]
    start = doc["best"]["objective"]
    start_sites = {
        r["netname"]: r["m1"][0] for r in api.get(f"{case(cid)}/routes").json()
    }
    assert doc["kind"] == "upload" and doc["best"]["valid"]
    assert doc["precision"]["status"] == "proved" and doc["reference"] is None
    assert doc["proof"]["verified"] and doc["proof"]["archived"] is False
    assert doc["proof"]["signature"] == doc["meta"]["signature"]
    assert doc["proof"]["exact_pair"] == doc["best"]["objective_pair"]
    assert doc["proof"]["gap"] == doc["proof"]["unresolved"] == 0
    assert doc["proof"]["lower_bound"] == start
    assert len(doc["meta"]["nets"]) == 100
    assert doc["diagnosis"]["counts"]["nets"] == 100
    assert not doc["experiments"] and not doc["turns"]
    version = api.get("/api/status").json()["advisor"]["revision"]
    # Questions do not launch or train the solver.
    answer = send(api, cid=cid, text="지금 목적함수와 평가 기준이 뭐야?")
    assert not answer["proposal"]
    assert not answer["experiments"] and "25" in answer["turns"][-1]["text"]
    doc = send(
        api,
        cid=cid,
        text="G1_0001부터 C4를 고정하고 먼저 배선해줘",
        focus=["G1_0002"],
        mark={
            "kind": "brush",
            "layers": ["m1", "m2", "m3", "m4"],
            "points": [[250, 2150], [360, 2250], [400, 2290]],
        },
        files=[
            (
                "files",
                ("우선전선.csv", b"netname\r\nG1_0003\r\nG1_0003\r\n", "text/csv"),
            )
        ],
    )
    p = doc["proposal"]
    assert p["expert"] == "fixed" and p["ai"] not in {"fixed", "baseline"}
    assert {"G1_0001", "G1_0002", "G1_0003"} <= set(p["focus"])
    assert p["region"] == [250, 2150, 400, 2290]
    assert doc["best"]["objective"] == start
    assert api.get("/api/status").json()["advisor"]["revision"] == version
    doc = post_comparison(api, doc)
    latest = doc["experiments"][-1]
    results = latest["results"]
    assert [r["mode"] for r in results] == ["baseline", "fixed", p["ai"]]
    assert results[0]["calls"] == 0 and all(r["calls"] > 0 for r in results[1:])
    assert p["pipeline"] == latest["pipeline"] == "verification_recovery"
    assert p["starting_route_sha"] == latest["starting_route_sha"]
    assert doc["proof"]["verified"] and not latest["adopted"]
    assert doc["best"]["valid"] and doc["best"]["objective"] <= start
    assert doc["best"]["objective"] == min(
        [start] + [r["objective"] for r in results if r["valid"]]
    )
    assert all(len(r["checks"]) >= 2 for r in results if r["valid"])
    update = latest["learning"]
    assert not update["updated"] and update["consent"] and update["revision"] == version
    assert api.get("/api/status").json()["advisor"]["revision"] == version
    # Replay retained results, including access to each immutable attempt.
    routes = api.get(f"{case(cid)}/export/routes").json()
    assert routes == api.get(f"{case(cid)}/routes").json() and len(routes) == 100
    assert {x["netname"] for x in routes} == {x["netname"] for x in doc["meta"]["nets"]}
    for i, r in enumerate(results):
        fetched = api.get(f"{case(cid)}/routes", params={"ver": f"{latest['id']}-{i}"})
        assert fetched.status_code == 200 and len(fetched.json()) == 100 - len(
            r["missing"]
        )
    log = api.get(f"{case(cid)}/export/log").json()
    assert log["experiments"][-1]["event_id"] == latest["event_id"]
    detail = log["experiments"][-1]["results"][1]
    plans = [r["details"]["assignment"] for r in log["experiments"][-1]["results"]]
    assert len({p["digest"] for p in plans}) == 1 and all(p["anchored"] for p in plans)
    assert all(start_sites[r["netname"]] == r["m1"][0] for r in detail["routes"])
    assert set(p["focus"]) <= set(detail["focus"])
    assert len(detail["details"]["passes"]) == 6
    assert {"G1_0001", "G1_0002", "G1_0003"} <= set(
        detail["details"]["passes"][2]["first"]
    )
    assert log["turns"][-1]["experiment"] == latest["id"]
    assert not any(e.get("evidence", {}).get("graph_scores") for e in log["events"])
    assert all(r["details"]["starting_route_sha"] == latest["starting_route_sha"]
               for r in log["experiments"][-1]["results"])
    assert detail["details"]["incumbent_paths"] == len(routes)
    assert log["experiments"][-1]["results"][0]["routes"] == routes
    csv_result = api.get(f"{case(cid)}/export/csv")
    costs = [
        float(row["objective"]) for row in csv.DictReader(io.StringIO(csv_result.text))
    ]
    assert len(costs) == 100 and math.isclose(
        sum(costs), doc["best"]["objective"], abs_tol=0.0001
    )
    with zipfile.ZipFile(
        io.BytesIO(api.get(f"{case(cid)}/export/archive").content)
    ) as package:
        assert package.testzip() is None
        assert {
            "problem/input_board.yaml",
            "problem/C4_candidate.csv",
            "problem/micro_bump.csv",
            "experiment.json",
            "solution/routing_result.json",
        } <= set(package.namelist())
        assert any(
            k.startswith("attachments/") and k.endswith(".csv")
            for k in package.namelist()
        )
    # An optimal incumbent must not turn a tie into an improvement label.
    followup = send(
        api,
        cid=cid,
        text="표시한 부분을 우회해줘",
        mark=dict(kind="box", points=[[280, 2130], [360, 2290]], layers=["m4"]),
        focus=["G1_0001"],
    )
    assert followup["proposal"]["expert"] == "avoid"
    assert followup["proposal"]["revision"] == version
    assert followup["proposal"]["report"]["verified"] is False
    again = post_comparison(api, followup, learn=False)
    assert (
        len(again["experiments"]) == 2
        and not again["experiments"][-1]["learning"]["updated"]
    )
    assert api.get("/api/status").json()["advisor"]["revision"] == version
    assert again["experiments"][0]["event_id"] == latest["event_id"]
    assert api.get(f"{case(cid)}/export/log").json()["experiments"][-1]["results"][1][
        "details"
    ]["soft_region"] == [280, 2130, 360, 2290]
    # A valid route import creates a new record. The parent experiment survives untouched.
    fork = send(
        api,
        cid=cid,
        files=[("files", ("routing_result.json", json.dumps(routes).encode()))],
    )
    assert fork["id"] != cid and fork["best"]["mode"] == "imported"
    assert not fork["proof"] and fork["precision"]["status"] == "imported"
    assert fork["best"]["objective"] == doc["best"]["objective"]
    assert len(api.get(case(cid)).json()["experiments"]) == 2
    print(
        "Verified CPU",
        [(x["mode"], x["calls"], x["objective"]) for x in results],
        "revision",
        version,
        "→",
        update["revision"],
    )


def test_zip_registered_red_mark_and_attachment_recovery(api):
    raw_zip = api.get("/api/samples/small_1/files")
    assert raw_zip.status_code == 200
    doc = send(
        api, files=[("files", ("small_1.zip", raw_zip.content, "application/zip"))]
    )
    cid = doc["id"]
    mapping = api.get(f"{case(cid)}/export/map")
    im = Image.open(io.BytesIO(mapping.content)).convert("RGB")
    width, height = im.size
    x, y = round(336 * width / 2500), round((5000 - 2208) * height / 5000)
    ImageDraw.Draw(im).rectangle(
        (x - 9, y - 9, x + 9, y + 9), outline="#ff0000", width=3
    )
    png = io.BytesIO()
    im.save(png, format="PNG")
    marked = send(
        api,
        cid=cid,
        text="표시한 부분을 우회해 줘",
        files=[("files", ("배선도.png", png.getvalue(), "image/png"))],
    )
    p = marked["proposal"]
    assert p["expert"] == "avoid" and "G1_0001" in p["focus"]
    x0, y0, x1, y1 = p["region"]
    assert x0 < 336 < x1 and y0 < 2208 < y1
    asset = marked["turns"][-2]["attachments"][0]
    img = api.get(f"{case(cid)}/asset/{asset['file']}")
    assert img.status_code == 200 and img.headers["content-type"].startswith(
        "image/png"
    )
    # An arbitrary reference picture has no coordinate alignment.
    flat = io.BytesIO()
    Image.new("RGB", (300, 200), "white").save(flat, format="PNG")
    ref = send(
        api,
        cid=cid,
        text="이 이미지를 어떻게 쓰는지 설명해줘",
        files=[("files", ("reference.png", flat.getvalue(), "image/png"))],
    )
    assert "region" not in ref["turns"][-2]["attachments"][0]
    assert "참고" in ref["turns"][-1]["text"]
    assert not ref["proposal"]
    assert api.post(f"{case(cid)}/compare/{p['id']}").status_code == 422
    # Invalid expert data must not remove or change the best known legal routing.
    bad = send(
        api,
        cid=cid,
        files=[("files", ("ids.csv", b"netname\nG1_9999\n"))],
        expected="error",
    )
    assert bad["best"] == doc["best"]
    good = send(api, cid=cid, text="C4를 재배정해 줘")
    assert good["proposal"]["expert"] == "reassign" and good["best"] == doc["best"]


def test_tunnel_without_empty_content_length(api):
    def proxied_post(url, body=b""):
        request = api.build_request("POST", url, content=body)
        request.headers.pop("content-length", None)
        return api.send(request)

    case_url = "/api/cases/" + "0" * 32
    for url in (case_url + "/retry", case_url + "/compare/" + "0" * 32):
        assert proxied_post(url).status_code == 404
        assert proxied_post(url, b"unexpected").status_code == 413
    assert proxied_post("/api/messages", b"unbounded").status_code == 413
    assert proxied_post("/api/continuity/restore", b"unbounded").status_code == 413
    queued = proxied_post("/api/samples/small_1")
    assert queued.status_code == 200
    fresh = done(api, queued.json()["id"])
    assert fresh["precision"]["status"] == "proved"
    assert fresh["proof"]["archived"] is False


def test_initial_job_is_async_and_not_requeued_on_poll(api):
    """Hold a failed proof job open and verify fallback claims no proof."""
    from precision import gateway

    started, release = threading.Event(), threading.Event()
    incoming = []

    def failed(path, progress, diagnose):
        incoming.append(sorted(p.name for p in path.iterdir()))
        progress("테스트 · 검증 대기")
        started.set()
        release.wait(12)
        raise RuntimeError("private-test-error")

    saved = api.cookies.get("rdl-studio")
    api.cookies.clear()
    try:
        with patch.dict(os.environ, RDL_SAMPLE="1"), patch.object(gateway, "solve", failed):
            first = api.get("/api/status").json()["cases"]
            assert len(first) == 1
            cid = first[0]["id"]
            try:
                assert started.wait(6)
                pending = api.get(case(cid)).json()
                assert pending["stage"] == "테스트 · 검증 대기" and not pending["best"]
                for _ in range(3):
                    assert [x["id"] for x in api.get("/api/status").json()["cases"]] == [cid]
            finally:
                release.set()
            fallback = done(api, cid)
        assert incoming == [["C4_candidate.csv", "input_small_1.yaml", "micro_bump.csv"]]
        assert fallback["precision"]["status"] == "failed" and not fallback.get("proof")
        assert fallback["best"]["valid"] and not fallback["best"].get("proof")
        assert "private-test-error" not in json.dumps(fallback)
        assert all(t["assignment"] == "periodic+HiGHS" for t in fallback["initial_search"]["trials"])
    finally:
        api.cookies.clear()
        if saved:
            api.cookies.set("rdl-studio", saved, domain="testserver.local", path="/")


def test_cpu_search_parallel_and_decisions_serialized(api):
    from storage.projects import owner
    from workflows.job_queue import SCHEDULER, analyze_in_order, launch

    running = [threading.Event() for _ in range(3)]
    release = threading.Event()
    observed = []

    def model(*args):
        return owner.get(), threading.get_ident()

    def worker(c):
        observed.append((c["id"], owner.get(), threading.get_ident(), analyze_in_order(None, {})))
        if c["id"] < 3:
            running[c["id"]].set()
            release.wait(10)

    def enqueue(i):
        token = owner.set("qa-owner-" + str(i))
        try:
            return launch(dict(id=i), worker, precision=i < 3)
        finally:
            owner.reset(token)

    with patch("workflows.components.advisor.recovery.analyze", model):
        gpu = SCHEDULER.submit(threading.get_ident).result(5)
        jobs = [enqueue(i) for i in range(3)]
        try:
            assert all(signal.wait(5) for signal in running)
            # A chat-style job must still execute during all three CPU solves.
            enqueue(3).result(timeout=2)
        finally:
            release.set()
            for job in jobs:
                job.result(timeout=5)
    assert len(observed) == 4
    assert len({tid for i, _, tid, _ in observed if i < 3}) == 3
    for i, who, tid, decision in observed:
        assert (tid == gpu) == (i == 3)
        assert who == "qa-owner-" + str(i)
        assert decision == (who, gpu)


def test_rejected_cases_never_persist(api):
    previous = api.get("/api/status").json()["cases"]

    def rejected(parts):
        r = api.post("/api/messages", files=parts)
        assert r.status_code == 422, r.text[:200]
        assert r.json()["detail"]

    rejected(upload()[:1])
    rejected([("files", ("invalid.zip", b"not a ZIP"))])
    rejected([("files", ("bad.png", b"not an image"))])
    rejected(upload() + [upload()[0]])
    rejected(upload() + [("files", ("missing.json", b"[]"))])
    route = [dict(netname="G1_0001", m1=[[1, 0]], m2=[], m3=[], m4=[])]
    rejected(upload() + [("files", ("bad_route.json", json.dumps(route).encode()))])
    assert api.get("/api/status").json()["cases"] == previous
    assert api.get("/api/cases/not-found").status_code == 404
    assert api.post("/api/samples/not-found").status_code == 422


def test_imported_wires_real_improvement_and_consent(api,tmp_path):
    """Start from an intentionally detoured valid route. Exercise the real subprocess."""
    from tests.test_recovery_ai import make_case
    problem = make_case(tmp_path / "one")
    rows = [dict(netname="G1_private0", m1=[[80,80],[112,80]],
                 m2=[[112,80],[176,80]], m3=[[176,80],[176,208]],
                 m4=[[176,208],[144,208]])]
    files = [("files",(f.name,f.read_bytes())) for f in problem.iterdir()]
    files.append(("files",("routing_result.json",json.dumps(rows).encode())))
    before = api.get("/api/status").json()["advisor"]["revision"]
    for i,consent in enumerate((False, True, True)):
        project = send(api,files=files)
        cid = project["id"]
        assert project["best"]["valid"] and not project.get("proof")
        plan = send(api,cid=cid,text="C4를 고정하고 먼저 배선해줘",focus=["G1_private0"])
        after = post_comparison(api,plan,learn=consent)
        exp = after["experiments"][-1]
        assert exp["adopted"] and after["best"]["objective"] < project["best"]["objective"]
        assert not after["best"].get("proof")
        assert api.get(case(cid)+"/routes",params={"ver":exp["id"]+"-0"}).json()==rows
        assert exp["learning"]["updated"] == (i == 1)
        assert api.get("/api/status").json()["advisor"]["revision"] == before + int(i>0)


"""Optional local-only integration check. Run as python -m diagnostics.verify_supabase.

The API is exercised in memory. No tunnel, model server, or training job starts.
Only this run's random schema, private bucket and temp workspace are touched.
"""

import hashlib
import json
import os
import tempfile
import time
import uuid
from pathlib import Path

from operations import database_config as config


def main():
    import psycopg
    from psycopg import sql

    if not config.DBFILE.is_file():
        raise RuntimeError("Start the local Supabase service first.")
    if not __debug__:
        raise RuntimeError("Run without -O so verification assertions are enabled.")
    env = config.app_env()
    if not (
        env["DATABASE_URL"].endswith("@127.0.0.1:55441/postgres")
        and env["RDL_STORE_URL"] == "http://127.0.0.1:55442"
    ):
        raise RuntimeError("Refusing a non-local Supabase target.")

    tag = uuid.uuid4().hex
    schema, bucket = "check_" + tag, "check-" + tag
    with (
        tempfile.TemporaryDirectory(prefix="rdl_check_") as tmp,
        psycopg.connect(
            host="127.0.0.1",
            port=55441,
            dbname="postgres",
            user="postgres",
            password=config.config()["PG_SECRET"],
            connect_timeout=6,
            autocommit=True,
        ) as admin,
    ):
        area = Path(tmp)
        env["DATABASE_URL"] += "?options=-csearch_path%3D" + schema
        os.environ.update(
            env,
            RDL_SAMPLE="1",
            RDL_PREHEAT="0",
            RDL_QWEN_DIR="",
            RDL_TRAIN="0",
            RDL_DATA=tmp,
            RDL_EDGE_FILE=str(area / "edge.txt"),
            RDL_CHECKPOINT_DIR=str(area / "checkpoints"),
            NO_PROXY="127.0.0.1",
        )
        from storage import private_files as objects
        from storage.projects import BASE, DB

        if BASE != area.resolve() or objects.BASE_URL != env["RDL_STORE_URL"]:
            raise RuntimeError("Run as a standalone diagnostic process.")
        name = sql.Identifier(schema)
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(name))
        try:
            admin.execute(
                sql.SQL("GRANT USAGE, CREATE ON SCHEMA {} TO rdl_api").format(name)
            )
            with DB.connect() as conn:
                if conn.exec_driver_sql("select current_schemas(false)").scalar() != [
                    schema
                ]:
                    raise RuntimeError("Test schema isolation failed.")
            objects.BUCKET = bucket
            objects.request(
                "POST",
                "/bucket",
                json.dumps(dict(id=bucket, name=bucket, public=False)).encode(),
            )
            try:
                objects.prepare_bucket()
                report = exercise(area)
            finally:
                # DELETE is scoped to the newly created, never shared, bucket.
                keys = [
                    row[0]
                    for row in admin.execute(
                        "SELECT name FROM storage.objects WHERE bucket_id = %s",
                        (bucket,),
                    )
                ]
                if keys:
                    objects.request(
                        "DELETE",
                        "/object/" + bucket,
                        json.dumps({"prefixes": keys}).encode(),
                    )
                objects.request("DELETE", "/bucket/" + bucket)
        finally:
            DB.dispose()
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(name))
    report["isolated_resources_removed"] = True
    print(json.dumps(report, ensure_ascii=False, indent=2))


def exercise(area):
    from api.app import app
    from api.guest_access import INVITE
    from storage.projects import DB, table, select
    from storage import private_files as objects
    from fastapi.testclient import TestClient

    ROOT = config.ROOT
    (area / "edge.txt").write_text("team.rdl.test", encoding="ascii")
    url = "https://team.rdl.test"
    report = {}

    def ok(r, status=200):
        if r.status_code != status:
            raise AssertionError((r.status_code, r.text[:200]))
        return r

    def done(client, cid):
        until = time.monotonic() + 600
        while time.monotonic() < until:
            doc = ok(client.get("/api/cases/" + cid)).json()
            if doc["status"] == "done":
                return doc
            if doc["status"] == "error":
                raise ValueError(doc["stage"])
            time.sleep(0.65)
        raise TimeoutError()

    headers = {"x-rdl": "studio", "origin": url}
    with TestClient(app, base_url=url, headers=headers) as a:
        b = TestClient(app, base_url=url, headers=headers)
        ok(a.get("/api/status"), 403)
        ok(a.get("/join/test"), 404)
        for client in (a, b):
            r = ok(client.get("/join/" + INVITE, follow_redirects=False), 303)
            assert (
                "httponly" in r.headers["set-cookie"].lower()
                and "secure" in r.headers["set-cookie"].lower()
            )
        first = ok(a.get("/api/status")).json()
        cid = first["cases"][0]["id"]
        doc = done(a, cid)
        assert (
            doc["best"]["proof"]["verified"]
            and doc["best"]["proof"]["archived"] is False
            and doc["reference"] is None
            and doc["precision"]["status"] == "proved"
            and doc["best"]["objective"] == doc["proof"]["lower_bound"]
            and doc["proof"]["signature"] == doc["meta"]["signature"]
        )
        report["default_cost"] = doc["best"]["objective"]
        report["fresh_proof"] = True
        assert len(ok(a.get("/api/status")).json()["cases"]) == 1
        assert cid != ok(b.get("/api/status")).json()["cases"][0]["id"]
        case = "/api/cases/" + cid
        for suffix in ("", "/routes", "/export/log", "/export/archive", "/export/csv"):
            ok(b.get(case + suffix), 404)
        ok(a.post("/api/messages", headers={"origin": "https://other.test"}), 403)
        # Experts can attach a CSV and test a hypothesis with learning disabled.
        prior = first["advisor"]["revision"]
        ok(
            a.post(
                "/api/messages",
                files={"files": ("nets.csv", b"netname\nG1_0001\nG1_0002\n")},
                data=dict(cid=cid, text="C4 고정하고 먼저 배선해 줘"),
            )
        )
        p = done(a, cid)
        assert p["proposal"]["focus"] == ["G1_0001", "G1_0002"]
        asset = case + "/asset/" + p["turns"][0]["attachments"][0]["file"]
        ok(a.get(asset))
        ok(b.get(asset), 404)
        target = case + "/compare/" + p["proposal"]["id"]
        ok(b.post(target), 404)
        ok(a.post(target))
        res = done(a, cid)
        assert not res["experiments"][-1]["learning"]["consent"]
        assert ok(a.get("/api/status")).json()["advisor"]["revision"] == prior
        report["anonymous_isolation"] = True
        report["opt_out_no_training"] = True
        report["verified_competitors"] = [
            s["calls"] for s in res["experiments"][0]["results"]
        ]
        # Single coordinate CSV. Remove a used C4 and keep other CSV + YAML intact.
        raw = (ROOT / "samples/small_1/C4_candidate.csv").read_bytes().splitlines()
        import csv

        pairs = list(csv.DictReader(b"\n".join(raw).decode("utf-8-sig").splitlines()))
        xy = ok(a.get(case + "/routes")).json()[0]["m1"][0]
        skip = next(
            i
            for i, r in enumerate(pairs, 1)
            if list(map(float, [r["C4_x"], r["C4_y"]])) == xy
        )
        raw.pop(skip)
        body = b"\n".join(raw) + b"\n"
        replica = ok(
            a.post(
                "/api/messages",
                files={"files": ("C4_candidate.csv", body)},
                data=dict(cid=cid),
            )
        ).json()["id"]
        assert replica != cid
        fork = done(a, replica)
        assert not fork["proof"] and fork["best"]["valid"]
        assert done(a, cid)["best"]["objective"] == report["default_cost"]
        report["new_csv"] = {
            "old": report["default_cost"],
            "new": fork["best"]["objective"],
            "proof": False,
            "valid": True,
        }
        for i in range(150):
            with DB.connect() as conn:
                pending = (
                    conn.execute(
                        select(table.c.pending).where(table.c.id.in_([cid, replica]))
                    )
                    .scalars()
                    .all()
                )
            if not any(pending):
                break
            time.sleep(0.2)
        assert len(pending) == 2 and not any(pending), "Storage mirror did not finish"
        key = (
            replica
            + "/"
            + hashlib.sha256(body).hexdigest()
            + "/problem/C4_candidate.csv"
        )
        assert objects.request("GET", "/object/" + objects.BUCKET + "/" + key) == body
        report["supabase_private_roundtrip"] = True
        key1 = ok(a.post("/api/continuity/export", content=b"")).content
        key2 = ok(a.post("/api/continuity/export", content=b"")).content
        assert key1 != key2 and len(key2) < 1024
        changed = "https://next.rdl.test"
        (area / "edge.txt").write_text("next.rdl.test", encoding="ascii")
        ok(a.get(case), 403)
        with_client = TestClient(
            app, base_url=changed, headers={"x-rdl": "studio", "origin": changed}
        )
        ok(with_client.post("/api/continuity/restore", content=key2), 403)
        ok(with_client.get("/join/" + INVITE, follow_redirects=False), 303)
        ok(with_client.get(case), 404)
        ok(with_client.post("/api/continuity/restore", content=key1), 403)
        ok(with_client.post("/api/continuity/restore", content=key2), 200)
        assert done(with_client, cid)["best"]["objective"] == report["default_cost"]
        assert done(with_client, replica)["best"]["valid"]
        report["simulated_change_of_origin_and_recovery"] = True
        report["db"] = first["db"]
    return report


if __name__ == "__main__":
    main()

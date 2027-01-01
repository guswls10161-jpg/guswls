"""Private Supabase Storage. Objects are immutable, retries idempotent, keys opaque."""

import os, json, hashlib, urllib.request, urllib.error, threading, logging, re

BUCKET = "routing-files"
BASE_URL = os.getenv("RDL_STORE_URL", "").rstrip("/")
KEY = os.getenv("RDL_STORE_KEY", "")
wake = threading.Event()
stop = threading.Event()
log = logging.getLogger(__name__)


def request(method, path, body=None, mime="application/json"):
    if not KEY or not BASE_URL:
        raise ValueError("Storage is not configured.")
    headers = {"Authorization": "Bearer " + KEY, "apikey": KEY, "Content-Type": mime}
    if path.startswith("/object/") and method == "POST":
        headers["x-upsert"] = "true"
    req = urllib.request.Request(
        BASE_URL + path, data=body, method=method, headers=headers
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        return resp.read()


def prepare_bucket():
    try:
        detail = json.loads(request("GET", "/bucket/" + BUCKET))
    except urllib.error.HTTPError as e:
        if e.code not in (400, 404):
            raise
        request(
            "POST",
            "/bucket",
            json.dumps(dict(id=BUCKET, name=BUCKET, public=False)).encode(),
        )
        detail = json.loads(request("GET", "/bucket/" + BUCKET))
    if detail.get("public") is not False:
        raise RuntimeError("Private bucket required")


def persist(c):
    from storage.projects import DATA, packed

    path = DATA / c["id"]

    def files():
        for item in (path / "problem").iterdir():
            if item.is_file():
                yield "problem/" + item.name, item.read_bytes()
        for turn in c["turns"]:
            for file in turn.get("attachments", []):
                name = file["file"]
                if not re.fullmatch(r"[a-f0-9]{32}/[0-9]{1,2}\.(?:png|csv)", name):
                    raise ValueError("Bad attachment key")
                yield "attachments/" + name, (path / name).read_bytes()
        if c["best"] and c["best"]["valid"]:
            yield "solution/routing_result.json", packed(c["best"]["routes"]).encode()

    marker = path / ".storage.json"
    done = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    for name, raw in files():
        digest = hashlib.sha256(raw).hexdigest()
        if done.get(name) == digest:
            continue
        key = f"{c['id']}/{digest}/{name}"
        request(
            "POST", "/object/" + BUCKET + "/" + key, raw, "application/octet-stream"
        )
        done[name] = digest
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(done), encoding="utf-8")
    tmp.replace(marker)


def sync():
    from storage.projects import DB, table, select, update

    with DB.connect() as con:
        docs = con.execute(
            select(table.c.doc, table.c.pending)
            .where(table.c.pending != None)
            .limit(15)
        ).all()
    for raw, version in docs:
        if stop.is_set():
            break
        c = json.loads(raw)
        try:
            persist(c)
            with DB.begin() as con:
                con.execute(
                    update(table)
                    .where(table.c.id == c["id"], table.c.pending == version)
                    .values(pending=None)
                )
        except Exception as exc:
            log.warning(
                "Retrying private Storage mirror later (%s)", type(exc).__name__
            )


def mirror():
    while not stop.is_set():
        wake.clear()
        try:
            sync()
        except Exception as exc:
            log.warning("Storage backlog deferred (%s)", type(exc).__name__)
        wake.wait(20)

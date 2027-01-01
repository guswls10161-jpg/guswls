"""Private configuration for the local, accountless Supabase deployment."""

import os
import secrets
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "state"
DBFILE = RUN / "supabase.env"


def config():
    if not DBFILE.exists():
        import jwt

        RUN.mkdir(exist_ok=True)
        secret = secrets.token_urlsafe(48)
        now = int(time.time())

        def issue(role):
            return jwt.encode(
                dict(role=role, iss="supabase", iat=now, exp=now + 10 * 365 * 86400),
                secret,
                algorithm="HS256",
            )

        settings = dict(
            PG_SECRET=secrets.token_hex(32),
            APP_SECRET=secrets.token_hex(32),
            JWT_SECRET=secret,
            SERVICE_KEY=issue("service_role"),
            ANON_KEY=issue("anon"),
        )
        with DBFILE.open("x", encoding="ascii", newline="\n") as f:
            f.writelines(k + "=" + v + "\n" for k, v in settings.items())
    return dict(
        line.strip().split("=", 1)
        for line in DBFILE.read_text(encoding="ascii").splitlines()
        if line.strip()
    )


def init_db():
    import psycopg
    from psycopg import sql

    cfg = config()
    with psycopg.connect(
        host="127.0.0.1",
        port=55441,
        dbname="postgres",
        user="postgres",
        password=cfg["PG_SECRET"],
        connect_timeout=8,
    ) as con:
        if not con.execute("select 1 from pg_roles where rolname='rdl_api'").fetchone():
            con.execute(
                sql.SQL("CREATE ROLE rdl_api LOGIN PASSWORD {}").format(
                    sql.Literal(cfg["APP_SECRET"])
                )
            )
        con.execute("CREATE SCHEMA IF NOT EXISTS studio")
        con.execute("GRANT USAGE,CREATE ON SCHEMA studio TO rdl_api")
        con.execute("ALTER ROLE rdl_api SET search_path=studio")
        con.execute("REVOKE ALL ON SCHEMA studio FROM PUBLIC, anon, authenticated")
        # No credentials printed.
    os.environ.update(app_env())
    import sys

    sys.path.insert(0, str(ROOT))
    from storage.private_files import prepare_bucket

    prepare_bucket()


def app_env():
    cfg = config()
    return dict(
        DATABASE_URL=f"postgresql+psycopg://rdl_api:{cfg['APP_SECRET']}@127.0.0.1:55441/postgres",
        RDL_STORE_URL="http://127.0.0.1:55442",
        RDL_STORE_KEY=cfg["SERVICE_KEY"],
        RDL_DB_LABEL="Supabase · 자체 호스팅",
    )


if __name__ == "__main__":
    import sys

    config()
    if "--init" in sys.argv:
        init_db()

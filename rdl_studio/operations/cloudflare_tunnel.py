"""The sole owner of the public hostname. Never enabled by a fresh ZIP."""

import hashlib, logging, os, re, subprocess, time
from config.settings import ROOT, LOGS, RUNTIME, SETTINGS, LOCAL
from .processes import (
    EDGE,
    INVITE as LINK,
    SHARE as ENABLE,
    alive,
    probe,
    launch,
    write,
)

CF = RUNTIME / ("cloudflared.exe" if os.name == "nt" else "cloudflared")
CF_HASH = "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264"
METRICS = SETTINGS["sharing"]["metrics_port"]
LOG = logging.getLogger("studio.tunnel")


def verified_binary():
    if not CF.is_file():
        return False
    with CF.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == CF_HASH


def invalidate(note):
    EDGE.unlink(missing_ok=True)
    write(LINK, note + "\n", "utf-8-sig")


class Tunnel:
    def __init__(self):
        self.proc = None
        self.hostname = ""
        self.started = 0
        self.next = 0
        self.backoff = 15
        self.inbox = LOGS / "tunnel.log"

    def tick(self):
        if not ENABLE.is_file():
            if self.proc:
                self.stop()
            return
        if not self.proc:
            if time.time() < self.next:
                return
            if not verified_binary():
                raise ValueError("cloudflared binary mismatch")
            invalidate(
                "Cloudflare 연결 중입니다. 연결되면 이 파일에 새 초대 링크가 표시됩니다."
            )
            self.inbox.write_text("", encoding="utf8")
            self.started = time.time()
            self.proc = launch(
                [
                    str(CF),
                    "tunnel",
                    "--no-autoupdate",
                    "--protocol",
                    "http2",
                    "--metrics",
                    f"127.0.0.1:{METRICS}",
                    "--url",
                    LOCAL,
                ],
                "tunnel",
            )
            return
        if self.proc.poll() is not None or (
            time.time() - self.started > 105 and not self.hostname
        ):
            self.stop()
            self.next = time.time() + self.backoff
            self.backoff = min(300, self.backoff * 2)
            invalidate(
                "임시 주소 연결에 실패했습니다. 자동으로 재시도합니다. 로컬 작업실은 사용 가능합니다."
            )
            return
        if not self.hostname:
            start = self.inbox.read_bytes()[:64000].decode("utf-8", "replace")
            m = re.search(
                r"https://((?!(?:api|www)\.)[a-z0-9-]+\.trycloudflare\.com)(?=[\s|/]|$)",
                start,
            )
            if m and probe(f"http://127.0.0.1:{METRICS}/ready") and alive():
                invite = (ROOT / "state/invite.key").read_text(encoding="ascii").strip()
                write(EDGE, m[1], "ascii")
                write(
                    LINK,
                    "https://"
                    + m[1]
                    + "/join/"
                    + invite
                    + "\n\n팀에만 공유해 주세요. 초대 링크를 가진 사람은 로그인 없이 사용할 수 있습니다.\n첫 줄 전체를 복사하세요. 새 주소가 발급되면 다시 공유하세요. "
                    + time.strftime("%Y-%m-%d %H:%M:%S")
                    + "\n",
                    "utf-8-sig",
                )
                self.hostname = m[1]
                self.backoff = 15
                LOG.info("Invite link refreshed")
        elif probe(f"http://127.0.0.1:{METRICS}/ready"):
            self.started = time.time()
        elif time.time() - self.started > 150:
            self.stop()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        self.hostname = ""
        invalidate(
            "현재 공유가 중단되었습니다. share.cmd를 실행하면 새 링크가 생성됩니다."
        )

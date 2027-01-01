"""Offline contract check only. No external process, network, or live sharing state."""

import tempfile, time
from pathlib import Path
from unittest.mock import Mock, patch
from operations import cloudflare_tunnel as host


def check(root):
    (root / "state").mkdir()
    (root / "state/invite.key").write_text("fixture", encoding="ascii")
    allow = root / "permission.test"
    edge = root / "current.test"
    link = root / "notice.test"
    allow.touch()
    with patch.multiple(
        host,
        ROOT=root,
        LOGS=root,
        ENABLE=allow,
        EDGE=edge,
        LINK=link,
        alive=Mock(return_value=True),
        probe=Mock(return_value=False),
        launch=Mock(side_effect=AssertionError("no process allowed")),
    ):
        for prefix in ["one", "two"]:
            route = host.Tunnel()
            route.proc = Mock()
            route.proc.poll.return_value = None
            route.started = time.time()
            name = "qa-" + prefix + ".trycloudflare.com"
            route.inbox.write_text(
                "https://api.trycloudflare.com/quick\n| https://" + name + " |\n"
            )
            host.probe.return_value = False
            route.tick()
            assert not edge.exists()
            host.probe.return_value = True
            route.tick()
            assert edge.read_text(encoding="ascii") == name
            assert (
                link.read_text(encoding="utf-8-sig").splitlines()[0]
                == "https://" + name + "/join/fixture"
            )
            allow.unlink()
            route.tick()
            assert not edge.exists() and "https" not in link.read_text(
                encoding="utf-8-sig"
            )
            allow.touch()
        assert not host.launch.called
        print(
            "PASS: simulated readiness, link replacement, revocation. No tunnel used."
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        check(Path(temp))


def test_invite_rotation(tmp_path):
    check(tmp_path)

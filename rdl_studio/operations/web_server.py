"""Single web worker. Graceful shutdown waits for queued computations."""

import threading, time
from config.settings import PORT
from .processes import WEB_STOP


def serve():
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(
            "api.app:app",
            host="127.0.0.1",
            port=PORT,
            access_log=False,
            proxy_headers=False,
            limit_concurrency=48,
        )
    )

    def monitor():
        while not server.should_exit:
            if WEB_STOP.exists():
                WEB_STOP.unlink(missing_ok=True)
                server.should_exit = True
                break
            time.sleep(0.5)

    threading.Thread(target=monitor, daemon=True).start()
    server.run()

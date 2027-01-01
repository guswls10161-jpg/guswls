"""Mirror project files. Verified corrective learning is synchronous and opt-in."""
import threading
from storage import private_files as objects
from contextlib import contextmanager


@contextmanager
def services():
    threads = []
    stop = threading.Event()
    if objects.BASE_URL:
        objects.stop.clear()
        threads.append(
            threading.Thread(target=objects.mirror, name="storage", daemon=True)
        )
    for t in threads:
        t.start()
    try:
        yield
    finally:
        stop.set()
        objects.stop.set()
        objects.wake.set()
        for t in threads:
            t.join(1)

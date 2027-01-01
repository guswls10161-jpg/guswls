"""Compile the bundled C implementation, never a user supplied path."""

import ctypes as ct
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "native"
LIBRARY = SOURCE / ("router.dll" if os.name == "nt" else "router.so")


def build():
    compiler = [sys.executable, "-B", "-m", "ziglang", "cc"] if os.name == "nt" else ["cc", "-fPIC"]
    with tempfile.TemporaryDirectory(dir=SOURCE) as temp:
        dest = Path(temp) / LIBRARY.name
        env = dict(
            os.environ,
            TMP=temp,
            TEMP=temp,
            TMPDIR=temp,
            ZIG_GLOBAL_CACHE_DIR=str(Path(temp) / "zig_global"),
            ZIG_LOCAL_CACHE_DIR=str(Path(temp) / "zig_local"),
        )
        subprocess.run(
            compiler + ["-O3", "-shared", "pressure.c", "-lm", "-o", str(dest)],
            cwd=SOURCE,
            env=env,
            check=True,
            timeout=240,
        )
        dest.replace(LIBRARY)
    return LIBRARY


@lru_cache(maxsize=1)
def native():
    if not LIBRARY.is_file():
        build()
    lib = ct.CDLL(str(LIBRARY))
    p, i, d = ct.c_void_p, ct.c_int, ct.c_double
    lib.flex_wire.argtypes = [p, i, i, p, p, p, i, i, d, d, d, i, p]
    lib.flex_wire.restype = i
    lib.remove_routes.argtypes = [p, i, i, i, p, p]
    lib.remove_routes.restype = None
    lib.sample.argtypes = [p, i, i, p, p, p, i, d, d, d, p, i, p]
    lib.sample.restype = i
    lib.deposit.argtypes = [i, i, p, p, ct.c_float]
    lib.deposit.restype = None
    lib.place.argtypes = [p, i, i, p, i]
    lib.place.restype = None
    return lib


if __name__ == "__main__":
    print(build())

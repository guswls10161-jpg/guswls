"""Shared Python environment for the isolated training and inference workers."""

import os
import sysconfig


def worker_environment(root, *, training=False):
    env = {
        key: value
        for key, value in os.environ.items()
        if not (
            key.upper() in ("DATABASE_URL", "RDL_STORE_KEY", "RDL_STORE_URL")
            or key.upper().startswith(("SUPABASE_", "CLOUDFLARE_", "TUNNEL_"))
        )
    }
    paths = [env.get("RDL_GPU_LIB", "")]
    if training:
        paths.append(sysconfig.get_path("purelib"))
        env.update(RDL_CHECKPOINT_DIR=str(root), CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env.update(
        PYTHONPATH=os.pathsep.join(filter(None, paths)),
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        USE_TF="0",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HOME=str(root / "hf"),
        TORCH_HOME=str(root / "torch"),
        CUDA_CACHE_PATH=str(root / "cuda"),
    )
    return env

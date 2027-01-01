"""Select the production model only if the local GPU has room, never evict other sessions."""

from config.settings import SETTINGS, STATE, resolve
from .processes import PYTHON, EDGE, HIDDEN
import os, subprocess, importlib.util


def free_gpu():
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=HIDDEN,
            check=True,
        )
        memory, cap = proc.stdout.splitlines()[0].split(",")
        return int(memory.strip()), float(cap.strip())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None, None


def plan():
    m = SETTINGS["model"]
    weights = resolve(os.environ.get("RDL_QWEN_DIR") or m["weights"])
    python = (
        resolve(os.environ.get("RDL_GPU_PYTHON") or m["python"])
        if m["python"] or os.environ.get("RDL_GPU_PYTHON")
        else PYTHON
    )
    library = resolve(os.environ.get("RDL_GPU_LIB") or m["libraries"])
    mode = os.environ.get("RDL_MODEL_MODE", m["mode"])
    reason = ""
    if mode == "cpu":
        reason = "CPU 모드 선택"
    elif not python.is_file():
        reason = "모델용 Python 실행 파일 없음"
    elif not (weights / "config.json").is_file():
        reason = "Qwen 본체 없음"
    elif (
        not (library / "torch").is_dir()
        and python == PYTHON
        and not importlib.util.find_spec("torch")
    ):
        reason = "GPU 패키지 없음"
    else:
        memory, cap = free_gpu()
        if memory is None:
            reason = "NVIDIA GPU 상태 확인 불가"
        elif cap < 8:
            reason = "GPU BF16 지원 필요"
        elif memory < 17408:
            reason = f"GPU 여유 {memory:,} MiB · 필요 17,408 MiB"
    return dict(
        mode=mode,
        reason=reason,
        python=str(python),
        library=str(library),
        weights=str(weights),
    )


def environment(database):
    p = plan()
    if p["mode"] == "gpu" and p["reason"]:
        raise RuntimeError(p["reason"])
    cfg = SETTINGS
    env = os.environ.copy()
    for name in (
        "DATABASE_URL",
        "RDL_STORE_KEY",
        "RDL_STORE_URL",
        "RDL_CHECKPOINT_DIR",
        "PYTHONPATH",
    ):
        env.pop(name, None)
    env.update(database)
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        USE_TF="0",
        RDL_DATA=str(STATE),
        RDL_EDGE_FILE=str(EDGE),
        RDL_HOSTS="127.0.0.1,localhost",
        RDL_TRAIN="0",
        RDL_REPAIR_LEARNING=str(int(cfg["learning"]["enabled"])),
        RDL_TRAIN_HOUR=str(cfg["learning"]["hour"]),
        RDL_TIMEOUT=str(cfg["server"]["task_timeout_seconds"]),
        RDL_QWEN_DIR="" if p["reason"] else p["weights"],
        RDL_GPU_PYTHON=p["python"],
        RDL_GPU_LIB=p["library"],
        RDL_DIALOGUE_MODULE=cfg["modules"]["dialogue"],
        RDL_SOLVER=cfg["modules"]["solver"],
    )
    return env, p

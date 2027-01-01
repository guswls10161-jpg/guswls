"""Run the trusted, configured solver in a bounded subprocess. Audit separately."""

import json, logging, os, sys, subprocess
from storage.projects import ROOT, packed
from routing import validate_result
from .components import SEED
from config.plugins import solver_target


def run(path, mode, focus=None, region=None, anchor=None, *, partial=None, resume_plan=None):
    request = dict(
        problem_dir=str(path),
        mode=mode,
        focus=focus or [],
        seed=SEED,
        region=region,
        anchor=anchor,
    )
    if partial is not None:
        request.update(partial=partial, resume_plan=resume_plan)
    # Routing only needs its bundled CPU libraries and the job in stdin.
    # Keep the DB, storage and model environment local to the web service.
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() != "DATABASE_URL"
        and not k.upper().startswith(("RDL_", "SUPABASE_", "CLOUDFLARE_", "TUNNEL_"))
    }
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-s", "-m", "routing_worker", solver_target()],
            cwd=ROOT,
            encoding="utf-8",
            input=packed(request),
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=env,
            timeout=int(os.getenv("RDL_TIMEOUT", "240")),
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            "배선 계산 시간이 초과되었습니다. 이전 결과는 보존됩니다."
        ) from exc
    if proc.returncode:
        logging.warning("Solver exited: %s", proc.stderr[-1500:])
        raise ValueError(
            "배선기를 실행할 수 없습니다. 단자 간격과 배정 가능한 후보 수를 확인하세요."
        )
    res = json.loads(proc.stdout.strip().splitlines()[-1])

    return validate_result(path, res, mode=mode, seed=SEED)

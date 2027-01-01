"""Parallel physical search, a serialized GPU, and explicit workspace ownership."""

import logging
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from storage.projects import save, record

SCHEDULER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rdl")
PRECISION_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="precision")
_in_cpu_job = ContextVar("precision_job", default=False)


def analyze_in_order(problem, failed):
    """Serialise shared Qwen access while keeping CPU jobs independent."""
    from .components import advisor
    analyze = advisor.recovery.analyze
    if not _in_cpu_job.get():
        return analyze(problem, failed)
    ctx = copy_context()
    ctx.run(_in_cpu_job.set, False)
    return SCHEDULER.submit(ctx.run, analyze, problem, failed).result()


def launch(c, fn, *args, precision=False):
    def runner():
        _in_cpu_job.set(precision)
        try:
            fn(c, *args)
        except Exception as e:
            logging.exception("Job %s failed", c["id"])
            msg = (
                str(e)[:220]
                if isinstance(e, (ValueError, TimeoutError))
                else "작업을 완료하지 못했습니다. 실행 로그를 확인해 주세요."
            )
            c.update(status="error", stage=msg)
            record(c, "처리 중단", message=msg)
            save(c)

    # An anonymous browser owns a private workspace even after its HTTP
    # request ends. Do not inherit the queue worker's previous context.
    queue = PRECISION_POOL if precision else SCHEDULER
    return queue.submit(copy_context().run, runner)

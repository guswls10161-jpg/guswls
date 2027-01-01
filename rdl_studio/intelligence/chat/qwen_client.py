"""Private local model lifecycle. The caller handles deterministic CPU fallback."""

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from ..worker_runtime import worker_environment
from .policy_loader import load_policy


class Qwen:
    def __init__(self, state_dir):
        self.enabled = bool(os.getenv("RDL_QWEN_DIR", "").strip())
        self.state = "cold" if self.enabled else "disabled"
        self.error = None
        self.details = {}
        self.state_dir = Path(state_dir)
        self._lock = threading.RLock()
        self._process = None
        atexit.register(self.close)

    def _read(self, timeout):
        result = self._queue.get(timeout=timeout)
        if not isinstance(result, dict) or result.get("error"):
            reason = str(result.get("error")) if isinstance(result, dict) else "worker_exit"
            if "vram_needed" in reason:
                self.error = "Qwen 실행에는 여유 GPU 메모리가 17 GiB 이상 필요합니다."
            elif "cuda_needed" in reason:
                self.error = "BF16을 지원하는 CUDA 장치를 찾지 못했습니다."
            raise RuntimeError("worker_issue")
        return result

    @staticmethod
    def _reader(stdout, target):
        try:
            for line in stdout:
                try:
                    target.put(json.loads(line))
                except json.JSONDecodeError:
                    continue
        finally:
            target.put(None)

    def _fail(self):
        if not self.error:
            self.error = "Qwen을 사용할 수 없어 배선 기록과 한국어 명령 규칙을 사용합니다."
        self.close()
        self.state = "error"

    def warmup(self):
        with self._lock:
            if self.state == "ready":
                if self._process.poll() is None:
                    return True
                self.close()
            if self.state != "cold":
                return False
            self.state = "loading"
            self.error = None
            try:
                load_policy()
            except Exception as exc:
                self.error = f"대화 모듈을 확인해 주세요. 설정 RDL_DIALOGUE_MODULE ({type(exc).__name__})"
                self._fail()
                return False
            if not (Path(os.environ["RDL_QWEN_DIR"]) / "config.json").is_file():
                self.error = "지정한 모델 폴더에 Qwen3-8B가 없습니다."
                self._fail()
                return False
            env = worker_environment(self.state_dir)
            try:
                cmd = [
                    env.get("RDL_GPU_PYTHON") or sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    "-u",
                    str(Path(__file__).with_name("qwen_worker.py").resolve()),
                ]
                with (self.state_dir / "qwen.log").open("ab") as log:
                    self._process = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=log,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=env,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                self._queue = queue.Queue()
                threading.Thread(
                    target=self._reader, args=(self._process.stdout, self._queue), daemon=True
                ).start()
                self.details = self._read(timeout=240)
                if not self.details.get("ready"):
                    raise RuntimeError("no_ready")
                self.state = "ready"
                return True
            except (OSError, RuntimeError, queue.Empty):
                self._fail()
                return False

    def infer(self, request):
        with self._lock:
            if not self.warmup():
                return {}
            try:
                self._process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self._process.stdin.flush()
                return self._read(timeout=100)
            except (OSError, RuntimeError, queue.Empty):
                self._fail()
                return {}

    def close(self):
        with self._lock:
            p, self._process = self._process, None
            if p is not None:
                try:
                    p.stdin.close()
                    p.wait(timeout=3)
                except (subprocess.TimeoutExpired, OSError):
                    p.kill()
                    p.wait()
                finally:
                    p.stdout.close()
            self.state = "cold" if self.enabled else "disabled"

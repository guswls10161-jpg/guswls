# ASK 2027 · V23 RDL 배선 모델

네 개 금속층을 지나는 반도체 배선의 총길이와 꺾임 비용을 줄이고, 더 낮은 비용이 가능한지 별도로 검산하는 팀 실험이다. 이 폴더에 실행 코드, 학습한 가중치, 실험 기록을 모았다.

**[전체 ZIP 다운로드](https://github.com/guswls10161-jpg/guswls/archive/refs/heads/main.zip)** · [실험 결과](rdl_v23/README.md) · [모델별 역할](rdl_v23/METHOD.md) · [9개 문제 성적](rdl_v23/results/public_v23.csv) · [최종 LoRA](rdl_v23/qwen/adapters/stage2/)

ZIP 압축을 풀고 `guswls-main/V23`로 들어간다. 아래 명령은 이 폴더에서 실행한다. 이전 버전 번호가 붙은 폴더에는 V23이 사용하는 모듈과 모델만 들어 있다. **안쪽 `rdl_v23` 폴더만 복사하면 실행할 수 없다.**

## 원하는 작업부터 시작하기

| 할 일 | 준비물 | 시작 방법 |
|---|---|---|
| 실험 결과와 방식별 차이 보기 | 웹브라우저 | 다운로드한 [rdl_v23/report.html](rdl_v23/report.html)을 브라우저로 연다. 인터넷 연결이 필요 없다. |
| 배포 파일과 기록된 점수 확인 | Python 3.12 | `python team.py` |
| 공개 문제를 풀고 배선도 확인 | Windows x64, Python 3.12, 주최 측 벤치마크 | 아래 CPU 실행 절차를 따른다. GPU와 LLM 다운로드는 필요 없다. |
| 실제 Qwen의 규칙 순위 재계산 | BF16 지원 NVIDIA GPU, Qwen3-8B | 아래 GPU 실행 절차를 따른다. |

## 공개 문제 한 개를 원본부터 풀기

Windows PowerShell에서 64비트 Python 3.12로 가상 환경을 만든다. Python 실행기가 없으면 첫 줄의 `py -3.12`를 해당 버전의 `python`으로 바꾼다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe team.py
.\.venv\Scripts\python.exe team.py small_1 --data "D:\ASK_competition"
```

1. 주최 측 공개본의 압축을 풀고 예시 경로를 `small`, `medium`, `large`가 있는 본인 폴더로 바꾼다. 각 문제의 `problem` 폴더에서 YAML과 CSV 두 개를 읽고, `solution`의 `routing_result.json`과 `summary.json`은 기준 점수 검산에 쓴다. 파일명과 원본 바이트가 연구에 사용한 공개본과 일치해야 한다.
2. 실행기는 선택한 문제의 다섯 파일만 [해시 목록](public_inputs.json)과 대조해 로컬 `data/`에 복사한다. 첫 실행에서 Zig가 함께 제공한 C 소스를 빌드하므로 몇 분 걸릴 수 있다. 검산을 위해 Python의 `-O` 옵션은 사용하지 않는다.
3. HiGHS가 배정하고, GNN·PPO와 물리 배선기가 배선한다. Qwen이 미리 제안한 규칙과 HEM이 컷을 고르고 독립 검산기가 기하 제약과 목적함수 하한을 확인한다.
4. 마지막 줄에 출력되는 `viewer.html`을 열면 **내 PC에서 방금 계산한 배선도**를 볼 수 있다. 같은 폴더의 `route.json`이 경로이고 `demo.json`이 비용·시간·검산 기록이다. 매 실행은 `rdl_v23/demo/` 아래 새 폴더에 저장된다.

`small_1`을 `medium_2`나 `large_3` 등으로 바꿀 수 있다. 예시로 소형 1번의 실험 목적값은 37889.672995870797, 점수는 83.264976748814, 자체 검산 격차는 0이다. 배포 전 [9개 문제 재실행](team_checks.json)에서 모든 경로의 SHA-256 해시가 보관한 V23 결과와 일치했다. 실행 시간은 장비와 동시 작업 수에 따라 달라진다.

## Qwen3-8B와 학습한 어댑터를 직접 실행하기

CPU 배선 실험과 별개의 선택 작업이다. Python 3.11, RTX 3090 Ti 24GB, PyTorch 2.11.0+cu128 환경에서 확인했다. [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) 전체 가중치는 배포본에 포함하지 않았다.

```powershell
py -3.11 -m venv .venv-qwen
.\.venv-qwen\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-qwen\Scripts\python.exe -m pip install -r requirements-qwen.txt
.\.venv-qwen\Scripts\python.exe qwen_rank.py
```

기본 실행은 고정한 리비전의 모델을 Hugging Face에서 처음 한 번 내려받는다. 이미 모델이 있으면 마지막 명령에 `--base "D:\models\Qwen3-8B"`를 붙인다. 기존 Gemma 조사 문맥을 적용한 프롬프트로, 학습된 Qwen이 생성했던 8개 후보의 조건부 로그확률을 다시 계산한다. 저장된 1위 규칙은 `r+e*v>g10234`이다.

| 구성 요소 | 배포 내용 |
|---|---|
| Gemma 4 12B | [조사 코드와 선택 결과](rdl_v23/external/) 및 [문맥이 포함된 프롬프트](rdl_v23/qwen/protocol.json). 외부 검색은 연구 준비 단계에서 수행했다. |
| Qwen3-8B | [1·2차 LoRA](rdl_v23/qwen/adapters/), [Gemma를 뺀 비교용 가중치](rdl_v23/qwen/nogemma/adapters/), [학습 기록](rdl_v23/qwen/README.md) |
| GNN·PPO | [세 평가 묶음의 CPU 가중치](rdl_v20/lite/models/). 위험도 예측과 배선 순서·복구 결정을 담당한다. |
| HEM | [모델과 학습 코드](rdl_v23/hem/). 현재 LP에서 유효한 컷의 개수와 순서를 정한다. |
| 수리 검증 | [물리 배선과 정수 증명](rdl_v17/), [컷 생성](rdl_v20/cuts20/), [기하 검증](research/verify.py) |

## 결과와 배포 범위

공개 9개에서 자체 검산 점수는 **80.975067012581점**이다. 순수 수리 방식과 V21 고정 규칙도 같은 점수였다. 같은 실행에서 증명 시간 합계는 순수 수리 846.79초, V21 고정 366.34초, V23 전체 585.59초였다. 공식 채점과 미공개 문제 성능은 확인되지 않았다. [실험별 측정치](rdl_v23/results/official_summary.csv)와 [AI 구성별 비교](rdl_v23/results/contributions.csv)를 함께 참고한다.

이 배포본은 모델 추론, 공개 문제 재실행, 저장된 결과 검토를 지원한다. 학습·탐색 코드는 연구 과정을 검토할 수 있게 보존했다. [연구실 전체 재현 기록](rdl_v23/RUN.md)은 별도 실험 환경용이다. 과거 버전의 학습 상태, Adam 체크포인트, 합성 데이터 전체, 외부 검색 캐시가 없으므로 이 저장소만으로 전체 연속 학습을 동일하게 다시 시작할 수 없다.

주최 측 원본, 제출용 경로 묶음, 개인 환경과 사전학습 원본은 공개 파일에서 제외했다. 배포본에서는 Python 경로를 현재 실행 환경에 맞추고 C 모듈 자동 빌드와 로컬 배선도 생성을 지원한다. 원래 학습한 수치 가중치와 배포 정책은 그대로 유지했다. Qwen3-8B의 [원본 라이선스](rdl_v16/base/LICENSE)와 [Gemma 원본 모델 정보](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf)를 참고한다.

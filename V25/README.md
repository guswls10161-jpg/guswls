# ASK 2027 · V25 반도체 배선 팀 공유본

같은 초기 배선에서 **단자를 다시 배정한 해**와 **AI가 고른 구역만 고친 해**를 얻는다. HiGHS가 전선별 경로를 다시 조합하고 두 검산기가 설계 규칙을 확인한다.

**[전체 ZIP 다운로드](https://github.com/guswls10161-jpg/guswls/archive/refs/heads/main.zip)** · [한 장 순서도](docs/pipeline.png) · [팀 가이드](docs/guide.html) · [실험 결과표](reference/results/instances.csv) · [검증 기록](reference/replay.json)

팀원은 압축을 풀고 **guswls-main/V25** 폴더로 들어간다. 설명을 읽으려면 `docs/guide.html`, 실험 결과를 비교하려면 `reference/report.html`을 브라우저로 연다. 두 문서는 설치 없이 오프라인으로 볼 수 있다.

## 1. 대형 사례를 직접 다시 배선하기

Windows x64, Python 3.12 기준이다. PowerShell에서 이 README가 있는 폴더로 이동해 실행한다. 첫 설치에는 인터넷이 필요하다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe team.py --verify
.\.venv\Scripts\python.exe team.py f007 gnn 3
```

첫 실행에 Zig가 C 배선기를 빌드한다. 이 예시는 Qwen 없이 3차 영역 GNN과 단자 변경 허용 규칙을 쓴다. 완료되면 초기 배선과 최종 배선의 비교 화면이 열린다. 매번 새로 만든 `runs/<실행 이름>/` 아래에서 `result.html`, 모델 선택 기록 `choices.json`, 비용 `summary.json`, 최종 경로 `picks/final/route.json`을 확인한다.

**실행 범위**는 검산된 초기 배선과 미리 계산한 단자 재배정 해에서 시작한다. 6개 구역의 특징을 다시 계산하고, 두 구역을 골라 실제 물리 재배선과 HiGHS MILP 재조합, 기하·정수 검산을 실행한다. 초기 GNN·PPO, 외부 논문 탐색, 원본 CSV부터 첫 해를 만드는 실험은 이 실행기에 포함하지 않았다.

## 2. 학습한 Qwen3-8B까지 사용하기

[1~3차 LoRA](weights/LoRA/)와 [영역 GNN](weights/GNN/)은 포함했다. 약 16.4GB인 [사전학습 본체](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)는 다음 명령으로 처음 한 번 내려받는다. 20GB 이상의 디스크 여유를 권장한다. CPU에서 36개 층을 계산하므로 PC에 따라 몇 분이 걸릴 수 있다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-qwen.txt
.\.venv\Scripts\python.exe setup_qwen.py
.\.venv\Scripts\python.exe team.py f007 both 3
```

설치 도구는 [고정한 리비전과 파일 해시](weights/base_manifest.json)에 맞춰 필요한 7개 파일만 `weights/Qwen3-8B/`에 받는다. 이후 실행은 오프라인으로 가능하다. 같은 원본이 이미 있다면 내려받는 명령 대신 아래처럼 경로만 지정해 검증할 수 있다. [원본 라이선스](weights/Qwen-LICENSE.txt)

```powershell
$env:RDL_QWEN_BASE = "D:\Models\Qwen3-8B"
.\.venv\Scripts\python.exe setup_qwen.py --verify-only
.\.venv\Scripts\python.exe team.py f007 both 3
```

## 3. 어떤 조건을 비교할까?

`team.py 문제ID 모드 학습회차` 순서다. `team.py --list`로 56개 ID를 볼 수 있다. `--no-open`을 붙이면 자동으로 브라우저를 열지 않는다. 3차까지 한 번도 학습에 쓰지 않은 신규 15개는 **f000~f014**다. 기존 41개는 3차 학습에 편입했다.

| 모드 | 고칠 구역을 고르는 방법 | 구역별 행동 |
|---|---|---|
| `rule` | 우회 비용 등 고정 규칙 | 단자 변경 허용 |
| `fixedB` | 같은 규칙 | 단자 고정 |
| `gnn` | 영역 GNN | 단자 변경 허용 |
| `qwen` | 고정 규칙 | Qwen이 유지·고정·변경 허용 중 선택 |
| `both` | 영역 GNN | Qwen이 세 행동 중 선택 |

비용은 4개 층의 길이 합(µm) + 25 × 꺾임 수다. 낮을수록 좋다. `f007 both 3`에서 확인한 902가닥의 비용은 다음과 같다.

| 초기 복구 | 단자 재배정 | 구역별 수정 중 최저 | 최종 조합 |
|---:|---:|---:|---:|
| 399,224.75 | 397,221.80 | 398,601.62 | **396,503.38** |

신규 15개에서 3차 결합 방식은 단자 재배정만 썼을 때보다 7개 개선, 8개 동률이었다. 총 절감액 910.79 중 고정 규칙으로도 824.02를 얻었다. 같은 GNN에서 Qwen을 붙인 경우 추가 비용 절감은 없었다. 이 값은 합성 사례 실험 결과이며 공식 대회 점수로 환산하지 않았다.

## 4. 학습 과정과 구현 살펴보기

- [영역 GNN 재학습](training/gnn/)은 139개 문제·834개 구역의 피드백으로 3회차를 다시 학습하고 배포 가중치와 비교한다.
- [Qwen 학습 기록과 손실 검산](training/qwen/)은 실제 관측 문장, 행동별 절감액, 학습 전후 점수와 LoRA 해시를 포함한다. 전체 GPU 파인튜닝을 재개하는 구성은 제외했다.
- [영역과 행동 선택](app/inference.py) → [물리 배선](app/engine/engine25.py) → [경로 재조합](app/engine/evaluate25.py) → [MILP](app/solver/flex/blend24.py) 및 [기하](app/research/verify.py)·[정수](app/solver/arcs/strict15.py) 검산 순으로 읽으면 된다.
- [실험 계획](reference/PROTOCOL.md) · [방식별 비용](reference/results/comparison.csv) · [모델별 선택](reference/results/policies.csv) · [시간 기록](reference/results/timings.csv)

[배선 사례](app/cases/)에는 팀이 변형해 만든 합성 배치, 계산 규칙, 복구 상태와 비교용 경로가 있다. C4 후보 격자는 규격과 칩 가로·세로 길이로 실행 시 생성한다. 주최 측 원본 파일, 제출 경로 묶음, 개인 환경, 과거 버전 폴더는 배포에서 제외했다.

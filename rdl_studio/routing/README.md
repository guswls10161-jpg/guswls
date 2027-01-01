# 배선 엔진 교체 및 검산

이 폴더는 C4 제약, 물리 경로 생성, 혼잡 완화, 경로 재조합 및 이중 검산을 지원한다. 신규 입력의 첫 배선은 [정밀 모듈](../precision/README.md)이 총괄한다. [공용 복구 모듈](../precision/primary/intervene.py)을 서비스와 명령행에서 사용한다.

## 어디를 바꿀까

| 담당 | 시작할 파일 | 입출력 |
|---|---|---|
| 첫 배선, C4 정밀 배정, 하한 재검산 | [정밀 모듈](../precision/gateway.py) | 좌표 CSV 두 개와 YAML → 해와 증명 기록 |
| 복구와 전문가 수정 | [공통 진입점](../precision/primary/intervene.py) | 문제 폴더와 전략 → 배선 후보, 비용, 실패 기록 |
| 초기 C4 선택과 국소 재배정 | [c4_assignment.py](c4_assignment.py) | 단자와 밀도 제약 → 전선별 C4와 목표 길이 |
| 경로를 생성하는 C 함수 | [native_router.py](native_router.py), [native/](native/) | 격자, 연결점, 길이 범위 → 물리 경로 |
| 혼잡 구역을 피한 국소 복구 | [congestion_repair.py](congestion_repair.py) | 실패·혼잡 정보 → 추가 후보 |
| HiGHS 정수계획 | [path_selection.py](path_selection.py), [path_metrics.py](path_metrics.py) | 후보별 비용·충돌 → 함께 쓸 경로 목록 |
| 입력과 해 검산 | [input_validation.py](input_validation.py), [exact_geometry.py](exact_geometry.py), [spacing_checks.py](spacing_checks.py), [same_net_check.py](same_net_check.py) | 좌표·규칙·경로 → 길이, 꺾임, 제약 통과 여부 |
| 새 배선기의 결과 확인 | [solver_contract.py](solver_contract.py) | 외부 배선기의 JSON → 검산한 응답 또는 오류 |

## 실행

Windows PowerShell에서 이 PC의 전용 파이썬으로 실행하는 예시다. 출력은 JSON, 오류는 표준 오류로 나간다. 실행 오류의 종료 코드는 2다.

```powershell
$python = ".\runtime\python\python.exe"
& $python -B -m routing validate samples/small_1
& $python -B -m routing solve samples/small_1
& $python -B -m routing solve samples/small_1 --mode fixed --focus G1_0001 G1_0002 --seed 30
& $python -B -m routing solve samples/small_1 --mode avoid --region 300 2200 600 2400
& $python -B -m unittest -v routing.test_routing
& $python -B -m routing.verify_baseline
```

다른 환경에서는 이 모듈의 [requirements.txt](requirements.txt)를 설치한 뒤 같은 명령에 해당 환경의 Python을 사용한다. Windows x86-64용 `native/router.dll`을 동봉했다. Linux는 C 컴파일러를 설치하고 `python -B -m routing build`로 빌드한다. Windows에서 DLL을 다시 빌드하려면 `ziglang==0.14.1`을 설치하고 이 DLL을 사용하는 작업이 종료된 뒤 같은 명령을 쓴다. `pressure.c`가 `flex.c`, `rays.c`를 포함한다.

전략이나 강조 영역을 별도로 지정하지 않는 CLI solve는 GraphSAGE와 정밀 모듈을 실행하고, 지원 범위를 벗어나면 기본 배선기로 유효성을 확인한다. 기본 웹 화면은 GPU가 준비되면 Qwen을 함께 사용한다. 별도 --mode 지정은 해당 실험 전략을 한 번 실행한다.

`routing.verify_baseline`은 보조 배선기를 같은 시드로 두 번 실행해 경로와 비용의 재현성을 검사한다. 정밀 엔진의 전체 재현 명령은 [여기](../precision/README.md)에 있다.

## 교체할 때 지킬 인터페이스

앱에서는 [routing_gateway.py](../workflows/routing_gateway.py)가 교체 가능한 배선기를 별도 프로세스로 호출한다. [studio.toml](../config/studio.toml)의 `[modules]` 아래 `solver`가 기본적으로 `"routing.solver:solve"`를 가리킨다. 예를 들어 새 파일을 `routing/custom_solver.py`로 만들고 그 안에 아래 서명을 받는 `solve` 함수를 구현했다면 `solver = "routing.custom_solver:solve"`로 바꾼다. `RDL_SOLVER` 환경 변수를 지정하면 해당 값이 우선한다. `python -m routing solve`는 앱 설정과 별도로 동봉한 엔진을 직접 실행한다.

```python
from routing import solve, validate_result

request = dict(problem_dir="samples/small_1", mode="fixed",
               focus=["G1_0001"], seed=30, region=None, anchor=None)
raw = solve(**request)
checked = validate_result(request["problem_dir"], raw, mode="fixed", seed=30)
if checked["valid"]:
    print(checked["objective"])
```

새 함수는 위 여섯 키워드를 받고 JSON으로 직렬화할 수 있는 딕셔너리를 반환한다. 검산기와 증명 확인은 배선기를 교체해도 유지한다.

| 필드 | 의미 |
|---|---|
| `mode`, `focus` | 요청한 전략 이름, 실제 표시한 전선 ID 목록 |
| `valid`, `routes`, `missing` | 통과 여부, 경로 목록, 미연결 전선 목록. 각 전선은 두 목록 중 한 곳에 한 번만 등장 |
| `length`, `bends`, `objective` | 길이 합, 꺾임 수, 비용. 미완성 배선의 비용은 `null` |
| `calls`, `seconds` | 실제 물리 배선기 호출 횟수와 경과 시간 |
| `details.signature`, `details.seed` | `routing.load_case(problem_dir).signature`와 실험 시드 |
| `details.assignment.source`, `details.assignment.digest` | 초기 배정 출처와 64자리 SHA-256 소문자 해시. 기본 배선기는 전선 순서대로 C4의 x·y를 리틀엔디언 32비트 정수로 배열하고 목표 길이의 리틀엔디언 64비트 부동소수 배열을 이어 붙여 계산한다. |

서비스는 검산 비용과 일치하지 않는 응답을 거절한다. 교체한 함수가 임의로 붙인 증명은 제거한다. 추가 진단 정보는 `details` 안에 둔다. 수정 비교는 동일 입력, 초기 배정, 시작 경로와 난수 시드를 확인한다. 기준은 저장한 경로이고 수정마다 실제 호출 수를 기록한다.

## 입력과 출력

- 하나의 입력 폴더에 `micro_bump.csv`, `C4_candidate.csv`, YAML 설정 파일 한 개를 넣는다. YAML 이름은 자유이며 `.yaml`, `.yml`을 지원한다. 전선 이름은 `group_micro_id` 형식으로 앞자리 0을 포함한다.
- 지원 대상은 ASK의 4층 구조와 4 µm 격자다. 입력 경계는 축별 304~10,000 µm, 전선 최대 1,200개, 마이크로 범프 50,000개, C4 후보 5,000개, 그룹 64개, CSV 한 개당 4 MiB, YAML 64 KiB다. 단자 위치, 중복, 그룹 수, 48 µm 마이크로 범프 배치 격자, 152 µm C4 직사각형 격자와 설계 제약을 먼저 검사한다. C4 후보를 일부 제거해도 3×3 검사 영역의 실제 간격은 그대로 둔다. 웹 검산은 한 층에 전선별 최대 100개, 전체 최대 64,000개 경로점을 지원하며 공간 색인에 별도 메모리 한도를 둔다.
- `solve(problem_dir, mode, focus, seed, region, anchor)`의 `focus`는 전선 이름 목록이다. `region`은 왼쪽 아래가 원점인 실제 µm 좌표 `[xmin, ymin, xmax, ymax]`다. 임의로 그린 선은 웹에서 외접 사각형 및 대상 전선으로 바꾼다.
- `anchor`에는 현재 화면의 유효한 전체 배선 목록을 넘긴다. CLI에서는 `--anchor routing_result.json`으로 지정한다. 입력 배선을 이중 검산한 뒤 각 전선의 C4 배정을 공통 출발점으로 삼는다. 기존 전선별 전체 경로도 두 번의 경로 정수계획에 후보와 시작 해로 넣는다. 기존 유효 해와 새 결과 중 무엇을 채택할지는 상위 서비스가 결정한다.
- `valid`가 참일 때만 `objective = length + 25 × bends`를 비교한다. 미완성 결과는 `objective=null`이며 `routes`와 길이, 꺾임 수는 완성된 전선 부분만 포함한다. `missing`에서 미연결 목록을 확인한다. 제출용 JSON에는 유효한 결과의 `routes` 배열만 사용한다.
- `details.assignment.digest`는 출발 C4 좌표와 배선 길이 목표의 해시다. `details.passes`는 회차별 첫 8개 전선과 실패 수, 시도한 배정 변경 수를 남긴다. `details.changed_sites`는 최종 채택 경로에서 C4가 달라진 전선이다. `details.trial_failures`는 한 번 이상 막힌 전선과 실패 횟수다.

## 계산 순서

1. 전문가 재배선에서는 검산한 현재 경로의 C4를 출발점으로 쓴다. 신규 원본 탐색은 매번 처음부터 C4와 전선별 비용을 계산한다.
2. 다른 입력에서는 3×3 밀도를 지키는 주기 배치 세 개를 선형 할당으로 비교한다. 전선별 가까운 후보 최대 8개와 기존 후보를 유지해 HiGHS로 재배정한 다음 그룹 편차 비용을 줄이는 순열을 찾는다. 이때 출처는 `periodic+HiGHS`다. 세 주기 배치에서 모두 후보가 부족하면 가까운 후보 최대 24개와 선형 할당 후보를 모아 HiGHS가 밀도 제약을 직접 적용한다. 이런 경우에는 `sparse+HiGHS`로 표시한다. 검산된 기존 배선의 C4를 사용할 때는 `verified_routes`로 기록한다.
3. 모든 전략이 같은 난수 시드와 처음 두 번의 배선 결과를 공유하도록 계산한다. 각 전략은 세 번째부터 여섯 번째까지 아래와 같이 달라진다.

| 전략 | 전선 순서와 C4 후보 |
|---|---|
| `baseline` | 시드로 정한 순서 그대로 배선한다. |
| `fixed` | C4를 유지하고 표시한 전선부터 배치한 다음 주변 밀도·예상 길이에 따른 고정 순서를 쓴다. |
| `priority` | C4를 유지하고 이전 시도의 실패 횟수, 표시, 우회 비용에 따라 순서를 다시 계산한다. |
| `alternate` | 표시 영역 주변까지 다른 C4를 회차별로 시험하고 양립 가능한 조합을 뒤에서 고른다. |
| `reassign` | 실패·우회와 표시 정보를 보고 주변 전선의 C4를 제한된 정수계획으로 다시 배정한다. |
| `avoid` | 3~5회차에서 선택 사각형의 m2·m3 경로를 막아 우회 후보를 만든다. 이후 해당 영역의 혼잡 비용을 높인다. |

4. `path_selection.py`가 후보 경로 중 비용이 가장 낮은 조합을 혼합정수계획(MILP)으로 찾는다. 전선당 최대 하나의 경로, C4 중복·밀도, 전선 간 충돌, 그룹 길이 편차, 층별 비율을 적용한다. 미완성 시도에서도 가능한 경로를 모은다. 첫 결과를 얻은 뒤 실패한 전선과 표시한 전선을 중심으로 국소 후보를 추가한다. 이때 [ACORN](https://danboyne.github.io/ACORN/)에서 착안한 혼잡 이력과 감쇠를 적용한다. ACORN 실행 파일은 사용하지 않는다.
5. 새 후보까지 넣어 다시 조합하고 Shapely 연속 거리 검사와 별도 정수 기하 검사를 수행한다. 동일 전선의 자기 근접, 범프나 비아 영역 재진입도 확인한다. [대회 Q&A 3477](https://aifactory.space/ko/competitions/9332/posts/qna/3477)에 따른 비율 상한 허용오차는 10⁻⁹다. 담당 팀이 구현한 검산기 두 개를 쓴다.

## 비교와 한계

- 복구 한 번의 기본 물리 배선 호출은 소형 1,050회, 중형 3,912회, 대형 5,988회다. 전선 수를 N, 국소 재탐색 수를 K라 하면 6N + 9K회이며 K는 최대 64다. 미완성 시 추가 복구와 MILP 비용이 달라질 수 있다. 저장한 기준 경로는 재배선하지 않는다.
- `avoid`는 유도 규칙이다. 배선 비용을 평가할 때 혼잡 비용은 빼고, 기존 경로도 최종 조합에 남긴다. 따라서 요청 영역에 전선이 남을 수 있다. `reassign` 역시 C4 변경을 강제하지 않는다.
- C 후보 생성기는 층별 직선 또는 중간층의 단일 꺾임 후보를 탐색한다. 신규 문제의 초기 길이 목표는 최대 2,900 µm다. MILP의 `Optimal`은 생성한 후보 집합에 한정된다. 대회 규칙하의 전역 최적성 증명이나 모든 신규 문제 해결을 보장하지 않는다.

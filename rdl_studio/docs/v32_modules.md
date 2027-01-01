> 이전 버전의 보관 자료입니다. 현재 동작은 [최신 안내](modules.md)를 확인하세요.

# 한 부분만 교체하기

웹에서 입력을 받으면 `api/app.py`가 작업을 분류합니다. 요청 처리, 배선 계산, 모델 추론은 각자 맡은 일만 수행합니다.

```text
웹 입력 → api → workflows
                ├─ 새 문제 → 정밀 C4 배정 → AI 선택 배선·수리 배선 → 더 싼 유효 경로
                │           → 분기별 하한 증명 → 별도 프로세스 재검산 → 화면 표시
                ├─ 질문 → 대화 분류 → Qwen 답변 또는 검증된 배선 수치 안내
                └─ 실험 → 전문가 요청 + 전략 추천 → 기본·전문가·AI 각각 계산
                                      ↓
                        독립 배선 프로세스 → 경로 재검산
                                      ↓
                     유효성·비용 비교 → 채택 또는 기존 해 유지
                                      ↓
              동의한 비교만 → 순위 보정 → 추가 학습 후보 선별
                                      ↓
                    별도 기판 평가 통과 → 다음 추천에 적용
```

## 설정으로 배선기와 대화 정책 바꾸기

`config/studio.toml`은 공통 기본값입니다. 현재 PC에서만 바꿀 값은 `config/local.toml`에 추가하세요. 파일이 이미 있다면 저장소 등 기존 설정을 보존하세요. 같은 섹션이 두 번 나오면 TOML 오류가 납니다.

```toml
[modules]
solver = "extensions.example_solver:solve"
dialogue = "extensions.example_dialogue"
```

1. 위 예제 중 필요한 항목만 지정합니다. 로컬에서 검토한 Python 코드만 지정하세요. 웹 사용자나 첨부 파일이 실행 모듈을 결정할 수 없습니다.
2. `check_status.cmd`로 모듈 구조를 검사하고 `run_tests.cmd`로 기본 기능을 확인합니다.
3. 진행 중인 계산을 마친 뒤 `reload.cmd`로 반영합니다. 교체 전 검사에서 오류가 나면 기존 서버를 유지합니다. 개발 중 생긴 실행 오류는 `runtime/logs/web.log`에서 확인합니다.
4. 원복할 때는 변경한 항목을 지우고 다시 `reload.cmd`를 실행합니다. 포트·DB·운영 스크립트 변경은 변경 전에 `stop.cmd`로 종료한 뒤 `start.cmd`로 시작하세요.

### 배선기

- [예제 구현](../extensions/example_solver.py)은 실제 배선 결과의 `details.implementation`에 식별자를 더합니다. 실제로 새 알고리즘을 넣을 때도 같은 입출력 규격을 지킵니다.
- `workflows/routing_gateway.py`가 `routing_worker.py`를 별도 프로세스로 실행합니다. 입력은 `problem_dir, mode, seed, focus, region, anchor`입니다. 표준 출력은 결과 JSON에 사용하고 로그는 표준 오류로 보내세요.
- `routing/solver_contract.py`가 입력 지문, 시드, 실제 경로와 비용을 검산합니다. 엔진이 임의로 붙인 최적성 표시는 폐기합니다. 새로운 엔진의 세 전략이 서로 다른 초기 단자 배정이나 호출 수를 사용하면 학습 비교를 중단합니다.
- [첫 배선](../precision/gateway.py)은 별도 정밀 모듈입니다. 위 solver 설정은 전문가 비교와 정밀 모듈을 적용할 수 없는 입력의 보조 탐색을 담당합니다. 전체 성능을 확인할 때는 [9개 독립 실행 절차](../precision/README.md)를 사용하세요. 반면 기존 작업실에서 보이는 과거 결과는 자동으로 다시 계산하지 않습니다.

### 대화와 학습

- [대화 정책 예제](../extensions/example_dialogue.py)에서 `topic_for`는 일상 대화와 기판 질문을 나눕니다. `compose`는 Qwen에 전달할 지시와 대화 이력을 만듭니다. 전선 번호와 실험 의도 인식은 `intelligence/chat/intent.py`에서 다룹니다.
- 전략 모델 전체를 바꾸려면 `advisor = "intelligence:Advisor"`와 같은 형식으로 지정합니다. `config/plugins.py`의 메서드 검사와 `intelligence/advisor.py`의 반환 형식을 따릅니다.
- 대화가 저장돼도 자유 대화 원문이 자동으로 파인튜닝에 들어가지는 않습니다. 사용자가 동의하고 계산으로 확인한 전략 비교 결과를 순위 보정과 추가 학습에 사용합니다. 동일한 비교의 중복 반영을 막습니다.
- 기본 학습 시각은 호스트의 오전 3시입니다. 적격 기판 최소 12개가 필요하며 훈련 8개 이상, 별도 평가 4개 이상을 확보해야 합니다. Qwen LoRA와 GraphSAGE 후보의 별도 평가가 기준을 충족해야 교체합니다. 로딩 실패 시 이전 가중치로 돌아갑니다. 기준은 `intelligence/training/train_and_validate.py`의 `gate`를 확인하세요.
- 변경 전후 비교는 [검증 안내](verification.md)의 동일한 입력과 시드를 사용하세요. 기본 모델은 `intelligence/weights`, 추가 학습 기록은 `state/policy/continual`에 분리됩니다.

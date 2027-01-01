> 이전 버전의 보관 자료입니다. 현재 동작은 [최신 안내](README.md)를 확인하세요.

# 배선 조언과 학습

웹에서 메시지를 받으면 `Advisor.advise()`가 전선 번호와 표시 영역을 확인하고 대화인지 배선 요청인지 구분합니다. 대화는 답변으로 끝나고, 배선 요청은 전문가가 고른 전략과 비교할 AI 대안을 반환합니다. 실제 배선, 검산, 사용자 동의 확인은 상위 워크플로가 맡습니다.

| 수정할 내용 | 먼저 볼 파일 | 역할 |
| --- | --- | --- |
| 명령과 전선 번호 인식 | `chat/intent.py` | 대상 전선과 영역을 찾고 잘못된 번호를 걸러냅니다. |
| 일상 대화와 배선 질문 | `chat/dialogue.py` | 주제와 최근 대화에 맞춰 Qwen 메시지를 구성합니다. |
| 검증된 수치와 실행 안내 | `chat/answers.py` | 검산 결과를 근거로 답하고 확인이 필요한 요청을 구분합니다. |
| GPU 연결 오류 | `chat/qwen_client.py`, `chat/qwen_worker.py` | 별도 프로세스에서 Qwen3-8B를 실행합니다. 일반 대화에는 배선 전략 LoRA를 끕니다. |
| 전선별 특징과 전략 점수 | `graph.py`, `strategy.py` | GraphSAGE와 Qwen의 세 전략 점수에 우선 배선·영역 우회 후보와 온라인 보정을 반영합니다. |
| 결과에 따른 추천 보정 | `training/ranker.py` | 비교 결과를 이용해 다섯 전략의 순위를 보정합니다. |
| 배선 전략 모델 재학습 | `training/continual.py`, `training/finetune.py`, `training/train_and_validate.py` | 검증 사례를 선별하고 Qwen LoRA와 GraphSAGE를 학습한 뒤 미사용 기판에서 검사합니다. |
| 운영 가중치와 무결성 | `checkpoint_registry.py` | 승인된 모델의 위치와 해시를 제공합니다. 기본 가중치는 `weights/`에 유지합니다. |

## 대화 방식만 교체하기

예를 들어 `intelligence/chat/team_dialogue.py`를 만들고 기본 대화 구성에 한 가지 지시를 더할 수 있습니다.

```python
from .dialogue import topic_for, compose as default_compose


def compose(req, topic):
    messages = default_compose(req, topic)
    if topic == "board":
        messages[0]["content"] += "\n배선 용어는 처음 등장할 때 뜻을 짧게 설명하세요."
    return messages
```

프로젝트 루트의 `config/studio.toml`에서 `[modules]` 아래 `dialogue` 값을 `"intelligence.chat.team_dialogue"`로 변경합니다. 환경 변수 `RDL_DIALOGUE_MODULE`이 설정되어 있다면 그 값이 우선합니다. 설정을 검사한 뒤 서비스를 재시작합니다. 모듈은 Python 코드를 실행하므로 운영자가 검토한 로컬 파일만 지정합니다.

- `topic_for(message, context, prediction)`은 `"social"` 또는 `"board"`를 반환합니다.
- `compose(req, topic)`는 `role`과 비어 있지 않은 `content`를 가진 사전 목록을 반환합니다. 첫 메시지는 `system`, 마지막은 현재 `user`이며 그 사이는 `user`와 `assistant`가 한 쌍입니다.
- 두 함수는 동기 함수입니다. 분류 지시문까지 변경하려면 `TOPIC` 문자열을 추가합니다. 실행 명령과 검증된 사실을 처리하는 규칙은 독립적으로 유지됩니다.

## 어떤 결과를 학습하나

1. 상위 워크플로가 동의를 확인하고 기본 배선·전문가 제안·AI 대안의 실측값을 보냅니다. 대화 자체를 학습 정답으로 사용하지 않습니다.
2. `learn()`은 가벼운 순위 보정 모델을 업데이트합니다. `collect()`는 동일한 입력·시작 배정·난수·탐색량으로 비교한 결과를 따로 기록합니다. 두 후보가 모두 무효이거나 동률이거나 세 기본 전략 밖의 후보가 포함되면 대형 모델 학습에서는 제외합니다.
3. `scheduled_cycle()`은 서로 다른 기판을 학습용 최소 8개와 검증용 최소 4개로 나눌 수 있고 GPU가 준비되면 실행합니다. 각 모델과 결합 모델을 따로 검사합니다. 검증 성능이 하락하거나 결합 모델이 비용 개선·유효 배선 복구를 합쳐 두 건 이상 보이지 못하면 기존 가중치를 유지합니다.
4. 승인 후 새 모델을 불러오지 못하면 이전 선택으로 되돌립니다. `state/policy/continual/last.json`에서 최근 판단을, `active.json`에서 운영 중인 모델을, `candidates/<id>/metrics.json`에서 상세 결과를 확인할 수 있습니다. 기록 파일이 없다면 아직 해당 단계가 실행되지 않았을 수 있습니다.

## 진단과 성능 확인

프로젝트 루트에서 아래 명령을 실행합니다. 개별 검사 명령은 환경 변수 또는 기본값을 사용합니다. 변경한 모듈을 직접 검사할 때는 `RDL_DIALOGUE_MODULE`을 해당 모듈로 지정합니다.

```powershell
python -B -m intelligence.chat.qwen_worker --check
python -B -m pytest -q intelligence/tests -p no:cacheprovider
python -B -m intelligence.tests.benchmark_graph_cache
```

첫 명령은 GPU에 본체를 올리지 않고 대화 규약과 두 전략 가중치의 해시를 검사합니다. 실제 GPU 실행에는 로컬 Qwen 본체와 BF16을 지원하는 CUDA 장치, 여유 GPU 메모리 17 GiB 이상이 필요합니다. Qwen 연결이 실패하면 CPU의 GraphSAGE와 한국어 명령 규칙을 사용합니다. 모델 상태는 `Advisor.status()`, 작업 로그는 `state/policy/qwen.log`와 `state/policy/continual/train.log`에서 확인합니다.

마지막 명령은 같은 기판을 다시 열 때의 그래프 계산 비용만 측정합니다. 입력 내용과 가중치가 동일한 최근 기판 8개까지 계산 결과를 재사용합니다. 대화 내용과 전략 순위 보정 결과는 캐시에 넣지 않습니다. 이 측정에는 Qwen 응답 시간과 물리 배선 시간이 포함되지 않습니다.

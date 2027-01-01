# RDL Studio

## 검증과 복구

원본 CSV 두 개와 YAML로 먼저 단자를 배정하고 정밀 배선합니다. 완성한 배선은 검산 후 보존합니다. 미완성일 때만 배정 누락, 고정된 세 전선 충돌, 물리 배선 실패를 구분하고 복구합니다. 전역 하한 검사를 통과한 해에만 최적 표시가 붙습니다.

- [계산 과정과 운영 설정](docs/modules.md) · [이전 버전과 달라진 점 및 검증 결과](docs/verification.md)
- 전문가가 전선이나 영역을 지정하면 **현재 배선과 비교·검산**을 누르세요. 저장한 원래 경로, 전문가 수정, 복구 제안을 비교합니다. 예전 기록에 남은 미실행 제안은 다시 요청해야 합니다.
- 기존 프로젝트와 과거 비교 기록은 자동으로 다시 계산하지 않습니다. 새 방식으로 재계산하려면 공개 문제를 새로 열거나 원본 세 파일을 올리세요. 경로 JSON도 함께 올리면 해당 경로를 검산하고 보존합니다.

## GitHub에서 처음 실행하기

1. Windows x64에서 전체 ZIP을 짧은 경로로 풀고 이 폴더의 **install.cmd**를 실행하세요. 첫 설치 때 인터넷이 필요합니다. 내려받은 Python과 필수 패키지는 runtime 안에 둡니다. 웹 화면과 네이티브 배선기가 포함되어 있습니다.
2. **start.cmd**를 실행하면 [이 PC의 작업실](http://127.0.0.1:3141/)에서 소형 예제의 검산과 증명이 시작됩니다. 공용 PC에서는 같은 브라우저를 쓰는 사람끼리 기록을 볼 수 있으니 브라우저 프로필을 구분하세요.
3. 대화용 GPU가 있으면 서버를 종료한 후 **install_gpu.cmd**로 Qwen3-8B와 추론 패키지를 설치하세요. **install_sharing.cmd**는 외부 공유가 필요한 경우에만 설치합니다. CPU 기본 설치 상태에서는 check_status.cmd를 사용하세요. verify_install.cmd는 선택 설치한 두 항목까지 검사합니다.
4. [운영 관리 앱](desktop/RdlControl.exe)에서 서버와 모듈을 점검합니다. [관리 앱 설명](desktop/README.md)과 [설치 안내](../README.md)를 확인하세요.

신규 설치는 SQLite에 저장합니다. 로컬 설정 config/local.toml이 있으면 해당 설정이 우선합니다. 운영 중인 등록 정보와 대화, 비공개 파일, 로그인 키와 추가 학습 체크포인트는 들어 있지 않습니다.

| 할 일 | 실행 파일 | 동작 |
| --- | --- | --- |
| 내 PC에서 시작 | `start.cmd` | 기존 공유 설정을 유지합니다. 처음에는 외부 공유가 꺼져 있습니다. |
| 팀에 공개 | `share.cmd` | Cloudflare 임시 터널을 켜고 `team_invite.txt`를 엽니다. |
| 공유만 중단 | `stop_sharing.cmd` | 외부 주소를 해제하고 로컬 작업을 유지합니다. |
| 로그인 후 복구 | `enable_autostart.cmd` | 이 폴더의 실행기를 Windows 시작 폴더에 등록합니다. |
| 자동 실행 해제 | `disable_autostart.cmd` | 이 폴더의 등록만 해제합니다. |
| 모듈 교체 | `reload.cmd` | 모듈을 사전 검사한 다음 웹 프로세스를 교체합니다. |
| 서비스 종료 | `stop.cmd` | 외부 공유 설정도 끕니다. 저장된 작업 기록은 유지합니다. |
| 자동 테스트 | `run_tests.cmd` | 격리된 샘플 데이터를 사용합니다. |

## 팀에 접속 주소를 줄 때

- 호스트 한 대에서 `share.cmd`를 실행하고 `team_invite.txt` **첫 줄 전체**를 팀원에게 전달하세요. `/join/` 뒤의 키까지 있어야 로그인 없이 접속됩니다. 이 주소를 아는 사람은 누구든 사용할 수 있습니다. PC가 켜져 있고 인터넷이 연결돼 있어야 합니다.
- 로그인 후 자동 복구가 필요하면 `enable_autostart.cmd`도 한 번 실행하세요. 공유를 켜 둔 채 재부팅하면 Windows 사용자 로그인 뒤 서버와 터널을 다시 시작합니다. 주소가 바뀌면 초대 파일이 갱신됩니다. 메신저 발송은 수동입니다. 주소 변경 전에 웹에서 복구 파일을 저장해 놓으면 기존 작업실로 돌아올 수 있습니다.
- 개인별 독립 작업실을 사용합니다. ZIP을 다른 PC에서 실행하면 별도 서버와 저장소가 생깁니다. 여러 전문가의 학습 사례를 모으려면 운영자가 관리하는 **같은 서버의 초대 주소**로 접속하세요. 운영 폴더 자체를 통째로 공유하지 마세요.

## 고치려는 부분부터 찾기

| 담당 | 시작할 파일 | 찾아볼 자료 |
| --- | --- | --- |
| 첫 배선과 전역 최적성 증명 | [precision/gateway.py](precision/gateway.py) | [원본 9문제 재현과 독립 검산](precision/README.md) |
| 전문가 의견과 재배선 비교 | [비교 절차](workflows/compare_strategies.py) | [배선기 설명](routing/README.md) |
| Qwen 일상 대화와 배선 질문 | [intelligence/chat/dialogue.py](intelligence/chat/dialogue.py) | [AI 모듈 설명](intelligence/README.md) |
| 복구 분석과 검산 사례 학습 | [복구 모듈](intelligence/recovery.py) | [학습 조건](docs/modules.md) |
| CSV, 수정 비교, 최적해 표시 | [workflows](workflows) | [처리 순서](docs/modules.md) |
| 웹 화면, 배선도, 채팅 입력 | [web/src](web/src) | [웹 개발 설명](web/README.md) |
| HTTP API, 방문자별 기록, 파일 저장 | [api/app.py](api/app.py), [storage](storage) | [운영 안내](docs/operations.md) |
| 자동 실행, 서버 복구, 초대 주소 | [run_all.py](run_all.py), [operations](operations) | [운영 안내](docs/operations.md) |
| 실행 검사와 회귀 테스트 | [diagnostics](diagnostics), [tests](tests) | [검증 결과](docs/verification.md) |

Qwen은 대화와 복구 검사 제안에 사용합니다. 기본 auto 설정에서는 BF16 GPU에 최소 17 GiB의 시작 여유가 필요합니다. GPU가 없으면 CPU에서 설계 규칙과 검산 사례를 사용합니다. 단자 배정, 정밀 계산, 전문가 비교, 검산 및 동의한 개선 기록은 CPU로도 동작합니다. GPU를 확보한 뒤에는 reload.cmd로 모델을 불러올 수 있습니다.

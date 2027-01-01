# 운영·장애 확인

## 상태 확인

`check_status.cmd`에서 먼저 현재 서버, DB, 실행 모델과 외부 공유 상태를 확인합니다. 설정을 수정하면 현재 모델과 다음 시작 시 모델이 다를 수 있습니다.

| 증상 | 확인 위치와 조치 |
| --- | --- |
| 서버가 열리지 않음 | `runtime/logs/startup.log`, `supervisor.log`, `web.log` 순서로 확인합니다. 웹 기본 포트는 3141, 중복 실행 방지는 3142입니다. |
| 화면이 비거나 이전 상태로 보임 | `web/out/index.html`과 `web/out/_next`를 확인합니다. 소스를 수정했다면 [웹 개발 설명](../web/README.md)에 따라 정적 파일을 빌드합니다. |
| 배선 계산 실패 | 동일한 입력을 [배선 단독 검사](../routing/README.md)로 재현합니다. `runtime/logs/web.log`에서 배선 프로세스 오류도 확인합니다. |
| AI 답변이 규칙형으로만 나옴 | GPU 여유, `state/policy/qwen.log`와 `verify_install.cmd` 결과를 봅니다. 조건을 충족한 뒤 `reload.cmd`로 모델을 다시 불러옵니다. |
| 학습이 이뤄지지 않음 | 학습 동의와 서로 다른 기판 수, `state/last-cycle.json`, `state/policy/continual/train.log`를 확인합니다. |
| 팀원이 접속할 수 없음 | `runtime/logs/tunnel.log`와 `team_invite.txt`의 최신 주소를 확인합니다. 새 주소는 이전 주소를 대체합니다. 외부 공유가 꺼져 있으면 `share.cmd`로 시작합니다. |
| Supabase 응답 없음 | Docker 실행 여부와 `runtime/logs/database.log`를 봅니다. 데이터가 필요하면 DB 설정을 바꾸거나 볼륨을 지우기 전에 백업합니다. |

## 실행과 복구

호스트는 `run_all.py`에서 실행합니다. `operations/supervisor.py`가 저장소와 웹 서버를 시작하고 웹 프로세스가 종료되면 다시 실행합니다. `operations/cloudflare_tunnel.py`는 공유가 켜져 있을 때만 동작합니다. 터널의 실행 파일·준비 상태와 로컬 서버를 확인한 뒤 초대 파일을 갱신합니다. `reload.cmd`는 터널을 유지하고 계산을 마치는 동안 웹 접속이 잠시 중단될 수 있습니다.

Windows 로그인 자동 실행은 `operations/windows_startup.ps1`이 현재 사용자의 시작 폴더에 `RDL Studio.lnk`를 만듭니다. 다른 이름의 등록을 건드리지 않습니다. 이 폴더를 이동하기 전에는 자동 실행을 해제하세요. 새 위치에서 다시 등록할 수 있습니다. 자동 실행을 등록해도 로그인 전이나 전원이 꺼진 동안에는 동작하지 않습니다.

## 저장소 선택

ZIP은 `state/studio.db`의 SQLite와 로컬 파일을 사용합니다. 호스트에 Docker 또는 기본 WSL의 Docker가 준비돼 있다면 `config/local.toml`에 다음을 지정할 수 있습니다. 처음에는 컨테이너 이미지를 받기 위해 인터넷 연결이 필요할 수 있습니다.

```toml
[database]
mode = "supabase"
```

`operations/supabase.yaml`의 전용 스택 이름은 `rdl-studio-storage`이고 PostgreSQL은 55441, Storage는 55442를 사용합니다. 같은 PC에 같은 스택을 중복 생성하지 마세요. 서버를 종료해도 데이터 볼륨은 유지됩니다. `external` 모드에서는 호스트 환경의 `DATABASE_URL`이 필요하며 파일 미러링 시 `RDL_STORE_URL`과 `RDL_STORE_KEY`도 설정합니다. DB 전환 시 기존 자료를 자동 복사하지 않습니다.

## 공유용 ZIP을 다시 만들기

운영 데이터를 포함하지 않도록 `operations/build_release.py`에서 배포 폴더와 실행 파일을 지정합니다. 팀이 추가한 민감한 자료를 소스 폴더에 두지 마세요. 공유 전에 내용도 직접 확인합니다. PowerShell에서 다음을 실행합니다.

```powershell
.\runtime\python\python.exe -s -B -m operations.build_release --dest ..\team_studio.zip
```

기존 파일에 덮어쓰지 않으므로 새 파일명을 사용하세요. `state`, `config/local.toml`, `team_invite.txt`, 실행 로그와 개발 캐시는 제외합니다. 기존 작업을 보존할 때는 별도로 서비스를 종료하고 `state`와 DB, Supabase 데이터 볼륨을 안전하게 백업하세요. 공유 ZIP으로 운영 기록을 복원할 수 없습니다.

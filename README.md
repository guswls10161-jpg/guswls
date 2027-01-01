# ASK 2027 · RDL Studio

CSV 두 개와 YAML에서 C4 단자를 배정하고 4층 배선을 계산하는 Windows용 작업실입니다. 현재 버전은 원본 배선을 먼저 검산하고, 완성하지 못한 경우에만 단자 배정이나 경로를 수정합니다. 전문가가 제안한 수정은 저장된 실제 경로에서 출발해 같은 복구 엔진으로 검증합니다.

**[전체 ZIP 받기](https://github.com/guswls10161-jpg/guswls/archive/refs/heads/main.zip)** · [실행 안내](rdl_studio/README.md) · [공개 9문제 검증표](rdl_studio/docs/verified.csv) · [실패 복구와 검산](rdl_studio/docs/verification.md)

## 처음 실행하기

1. Windows x64에서 ZIP을 내려받고 전체를 짧은 경로에 풉니다. 폴더 안의 `rdl_studio`를 엽니다.
2. **`install.cmd`**를 실행합니다. 인터넷으로 Python 3.11과 필수 패키지를 이 폴더 안에 설치하고 100가닥의 예제 배선을 검산합니다. 기존 Python 환경이나 Node.js는 필요하지 않습니다.
3. **`start.cmd`**를 실행합니다. [내 PC의 작업실](http://127.0.0.1:3141/)에서 기판을 확인합니다. 첫 실행에서는 소형 1번을 계산합니다.
4. 종료할 때는 **`stop.cmd`**를 실행합니다. 관리 창은 `desktop/RdlControl.exe`입니다.

처음에는 이 PC에만 접속할 수 있습니다. 배선 계산, 이중 검산, 전문가 수정과 동의한 개선 사례 기록은 CPU에서 동작합니다. 새 작업실은 SQLite에 별도로 저장됩니다.

## 선택 설치

| 필요한 기능 | 서버를 정지한 상태에서 실행 |
|---|---|
| Qwen3-8B 대화와 복구 분석 | `install_gpu.cmd`로 CUDA 12.8용 PyTorch, 추론 패키지와 고정된 버전의 Qwen3-8B를 내려받습니다. BF16 지원 NVIDIA GPU와 모델 시작 시 17 GiB 이상의 여유 GPU 메모리가 필요합니다. |
| 팀원에게 임시 주소로 공유 | `install_sharing.cmd`로 Cloudflare 도구를 설치합니다. 실제 공유는 `share.cmd`로 시작하고 `stop_sharing.cmd`로 중단합니다. |
| 자동 검증 | `run_tests.cmd`로 배선 및 작업실 회귀 시험을 실행합니다. [독립 재검산 절차](rdl_studio/precision/README.md)에서 원본 증명 확인 방법을 볼 수 있습니다. |

Qwen 본체와 실행 환경은 설치할 때 받습니다. 공용 저장소에는 운영 DB, 개인별 대화, 초대 키, 작업 이력과 추가 학습 자료를 넣지 않습니다. 공개 문제 및 프로그램 검증용 예제는 포함됩니다.

## 공개 문제 결과

공개 9개 기판에서 이전 운영판과 동일한 비용을 확인했고, 9개 모두 독립 검산에서 전역 최적성 증명을 통과했습니다. 자체 환산 가중 점수는 **80.975067점**입니다. 비공개 채점 결과는 포함하지 않습니다.

[계산 과정](rdl_studio/docs/modules.md) · [복구 분석과 학습](rdl_studio/intelligence/README.md) · [배포 파일 지문](SHA256SUMS.txt)

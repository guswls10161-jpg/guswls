# 후속 탐색에서 실제로 확보한 배선 형상

> 팀 배포본 사용법 (`../../../README.md`) · 실험 원문 중 생략된 파일은 경로만 표시한다.

앞선 [Gemma 조사](../README.md)에서 회로와 무관한 측량 회사가 검색됐고 실제 배치를 확보하지 못했다. [원래 결정](../decision.json)을 잠근 다음 새로 수행한 탐색이다. 원래 학습이나 심사 대상 정책의 승격에는 사용하지 않는다. 후속 자료는 고정 모델의 전이 성능 확인을 위해 분리한다.

**결과** · 고정 질의와 Gemma 모두 서로 다른 공개 저장소에서 3개씩의 PCB 형상을 확보했다. Gemma가 더 많은 파일을 파싱했지만, 독립적인 채택 원본 수를 늘리지는 못했다. 두 실험군 모두 반도체 재배선층용 원본 설계나 RDL 정답을 직접 확보하지는 못했다.

## 1. 공개 출처와 실제 사용값

| 구분 | 직접 확인한 원본 | 이용 조건 표시 | 좌표 종류 | 사용한 고유 위치 |
|---|---|---|---|---:|
| Gemma | [ESP32 팬 제어기](https://github.com/merlindorin/esp32-fan-controller/blob/5091ade6413bb1850411fbff62fa7826882718a9/kicad/esp32-fan-controller.kicad_pcb) | [MIT](https://github.com/merlindorin/esp32-fan-controller/blob/5091ade6413bb1850411fbff62fa7826882718a9/LICENSE) | 배선 구간 양 끝 | 194 |
| Gemma | [OLIMEX FPGA 평가 보드](https://github.com/OLIMEX/iCE40HX1K-EVB/blob/91f3b5aff50258ddb40c021a21d4fd871633fc80/iCE40HX1K-EVB_Rev_B.kicad_pcb) | [Apache-2.0](https://github.com/OLIMEX/iCE40HX1K-EVB/blob/91f3b5aff50258ddb40c021a21d4fd871633fc80/LICENSE) | 비아 중심 | 279 |
| Gemma | [tsuraraGB 주 기판](https://github.com/rniwase/tsuraraGB/blob/04d25e09f39777cabaa92c77b82b80f0ed53e2da/pcb/main/tGB-main.kicad_pcb) | [BSD-3-Clause](https://github.com/rniwase/tsuraraGB/blob/04d25e09f39777cabaa92c77b82b80f0ed53e2da/LICENSE) | 비아 중심 | 89 |
| 고정 | [OrthoRoute 시험용 백플레인](https://github.com/bbenchoff/OrthoRoute/blob/2b2bc1cb83bc1e3e0f34bbcfefd8b926a38ad95d/TestBoards/TestBackplane.kicad_pcb) | MIT | 비아 중심 4,066개에서 표본 추출 | 1,000 |
| 고정 | [LoRa 라디오 기판](https://github.com/eugeniobaglieri/LoRa1276-breakout-board/blob/bed76a630742bf0b5f05afb73658d21a97eca203/LoRa.kicad_pcb) | MIT | 배선 구간 양 끝 | 52 |
| 고정 | [Urchin 키보드](https://github.com/duckyb/urchin/blob/02b1ab1315f3560f637eeaa8f375541f4fa621b9/main.kicad_pcb) | MIT | 비아 중심 | 53 |

profiles.json (`profiles.json`)에 출처·원문 해시·원문 이용 조건 파일·정규화 좌표와 검색 기록 링크가 있다. 입력은 불투명한 데이터 또는 텍스트로 저장했으며 외부 프로젝트의 프로그램은 실행하지 않았다. 사용 조건은 각 저장소의 공개 표기와 고정한 라이선스 파일을 참고했다. 공모전 외부 공유 전에는 설계별 이용 조건을 다시 확인한다.

## 2. 실제로 한 탐색과 비교의 한계

1. **질의 수정** · [첫 실험의 조건](protocol.json)에 측량 자료 오탐과 빈 검색 결과를 기록했다. Gemma는 이전 검색 결과를 받은 뒤 두 차례에 걸쳐 GitHub 키워드 네 개를 골랐다. 고정군에도 키워드 네 개를 적용했다. 두 실험군 모두 후보 저장소는 최대 14개까지 조사했다.
2. **별도 추가 탐색** · 제품보다 편집 소프트웨어와 예제 저장소가 많아 [제품 중심의 추가 조건](targeted_protocol.json)을 두 군에 적용했다. Gemma에는 특정 프로젝트 이름을 제공하지 않았다. 모델이 KiCad FPGA와 KiCad MotorController를 직접 제안 (`logs/hardware0.json`)했다. 고정군은 KiCad breakout과 KiCad keyboard를 사용했다. 양쪽에 최대 4개의 신규 저장소를 할당했다.
3. **자료별 검토** · 자동 선별 기준은 이용 조건 표시, 포크 여부, 이전 후보와의 중복, 크기, 파일 형식과 좌표 범위다. 저장소 한 곳에서 최대 3개 입력 파일을 확인했다. 마지막에는 출처와 예시 여부를 개별 검토하여 한 저장소에서 하나만 남겼다. [해시로 고정한 심사표](export.py)의 채택 판단은 소스 파일을 본 뒤 정했으며 솔버 성능 결과를 보지 않았다.
4. **형상 추출** · [파서](parser23.py)는 PCB 원문 안의 전역 비아 중심을 우선 추출한다. 유효한 비아가 부족할 때 구리 배선 구간의 양 끝을 사용한다. PCB에 상대적으로 배치된 부품 라이브러리 내부 좌표는 쓰지 않는다. 이동·축별 스케일 조정으로 실제 선택된 좌표의 경계 상자를 0~1로 정규화한다. 좌표 중복을 제거하고 축별 고유 위치가 3개 미만이거나 고유점 20개 미만인 자료는 제외한다. 1,000개 초과 시 좌표 해시 순으로 표본을 고른다. 이 방식은 절대 길이·종횡비·실제 전기적 연결성을 보존하지 않는다.

| 후속 검색 두 단계 합계 | 고정 질의 | Gemma |
|---|---:|---:|
| 저장소 질의 시도 | 6 | 6 |
| 오류 / 검색 결과 없음 | 1 / 0 | 0 / 1 |
| 후보 저장소 이름 중복 제거 | 128 | 90 |
| 파일 트리를 살펴본 저장소 | 18 | 18 |
| 실제 읽은 설계 파일 | 7 | 26 |
| 좌표 파싱과 공간 검사를 통과한 파일 | 3 | 11 |
| 출처 검토 후 채택한 서로 다른 원본 설계 | 3 | 3 |
| 최종 사용 위치 | 1,105 | 562 |

주요 실패도 남겼다. 모델의 5회 CPU 생성 중 2회는 단어 수와 문자 형식 제한을 벗어나 다시 생성했다. 고정군에서는 첫 breakout 검색 (`logs/f4.json`)이 호출 제한으로 실패했고 두 번째 조사 (`logs/f5.json`)에서 재조회했다. 후속 2단계의 합계에는 이 중복 시도도 포함한다. 1차 선별 중 Git 트리 API가 반환한 개체 ID와 commit 응답의 하위 tree ID를 동일시한 첫 확인은 실패했다. 첫 실패 파일을 유지하고 해당 HEAD의 불변 개체 ID로 원본을 조회한 다음 저장소가 제공한 Git blob SHA-1과 로컬 SHA-256으로 다시 대조한 기록이 trees 폴더의 *_retrieval_v2.json에 있다.

단순히 수집 URL 수를 비교하지 않도록 단계별 [기록](audit.json)과 채택·제외 사유 (`screen.json`)를 남겼다. 질의와 조사 저장소 수 상한은 같아도 첫 번째 소스 목록, 네트워크 응답, 조회한 파일 수, 기술 난도와 실행 비용은 서로 다르다. 표본도 작기 때문에 결과는 탐색 경로를 보완한 관측 사례로 해석한다.

## 3. 오프라인 검산

프로젝트 루트에서 다음을 실행한다. 검산 중 인터넷과 추가 모델 호출은 차단한다. 처음 잠근 결정의 해시가 바뀌면 검사를 중단한다.

~~~powershell
. .\rdl_v23\env.ps1
& $rt -B -X utf8 .\rdl_v23\external\followup\test_parser.py
& $rt -B -X utf8 .\rdl_v23\external\followup\verify.py
~~~

새로운 온라인 실험의 순서는 [plan.py](plan.py), [inventory.py](inventory.py), [targeted.py](targeted.py), [export.py](export.py)다. 새 실행은 인접한 별도 폴더에서 수행한다. Gemma는 CPU 4스레드에 한정하며 GPU 레이어를 사용하지 않는다. 검색 결과는 시점마다 달라질 수 있다. 새 원본은 기존 해시를 재사용하지 말고 출처와 라이선스 파일을 확인한 뒤 새로운 심사 목록을 별도로 잠근다. 이 실험의 기존 해시 목록은 저장된 자료 전용이다.

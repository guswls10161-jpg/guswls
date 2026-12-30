# V23 외부 탐색 실험

> 팀 배포본 사용법 (`../../README.md`) · 실험 원문 중 생략된 파일은 경로만 표시한다.

Gemma 4 12B가 외부 검색어를 정하고, 이전 결과를 읽고, 다음에 볼 논문과 파일 목록을 선택한다. 마지막에는 배치와 컷에 관한 가설을 작성한다. 이 폴더에서 실행한 모델의 가중치는 고정돼 있다. 이어지는 학습은 [Qwen 코드](../qwen/protocol23.py)에서 진행한다.

## 첫 실행 결과와 주의점

| 지표 | 고정 질의 | Gemma 4 12B |
|---|---:|---:|
| 시도한 도구 호출 | 11 | 11 |
| 응답에 결과가 있었던 호출 | 10 | 9 |
| 첫 9회 검색의 고유 URL | 64 | 66 |
| 그중 V22 목록에 없는 URL | 57 | 66 |
| 제목·설명의 어휘 검사 통과 URL | 36 | 12 |
| 별도 후속 인용·파일 목록 조회 결과 | 20 | 10 |
| 이번 자동 탐색에서 훈련용으로 승인한 새 원본 설계 | 0 | 0 |

Gemma는 OpenAlex 1차 검색의 g03-5 (`logs/g03.json`)에서 [HEM 논문](https://doi.org/10.48550/arxiv.2302.00244)을 선택했다. 같은 논문은 고정 질의 f03-3 (`logs/f03.json`)에도 있었고 이전 조사 (`../../research/v22_external_models/README.md`)에서 검토한 적이 있다. Gemma는 이 근거를 다시 찾아 Qwen에 컷 수와 배치 밀도에 관한 가설을 제공했다. 사전에 제공된 ATPlace 입력 중 1·3·6·8번을 골랐고 제안한 컷 상한은 2·4·8·10개다.

g02 (`logs/g02.json`)에서 나온 측량회사 3건은 전자 회로와 무관했다. 후보가 이 세 건으로 제한된 저장소 후속 조회 g10 (`logs/g10.json`)은 오류로 끝났다. 이 기록은 원본 검색량에는 포함하되 연구 근거와 모델의 학습용 형상 자료에서는 제외한다. g08 (`logs/g08.json`)은 빈 응답이었고 고정 질의 f07 (`logs/f07.json`)은 시간 초과였다. 현재 결과만으로 Gemma가 고정 질의보다 유용한 데이터를 더 잘 모은다고 볼 수 없다. 어휘 검사는 판정 기준에 따라 민감하며 실제 관련성에 대한 정답 라벨은 아니다.

## 검색의 실제 범위

| 단계 | 결정 주체 | 기록 |
|---|---|---|
| 문제점 진단 | 외부 모델이 배치 수, 보상 동점, 분기 비용을 포함한 익명 집계만 보고 두 가설과 검증안을 제시한다. 이때 Qwen의 설명, 공급받은 설계 이름 및 개별 공개판의 결과는 제공하지 않는다. | 초기 요청과 응답 (`logs/agent_diagnosis_0.json`) |
| 자료 탐색 | Gemma가 세 차례에 걸쳐 검색어를 생성한다. 회차마다 3개씩 호출하며 두 번째 회차에는 동아시아 언어를 포함한다. 검색엔진을 고를 수 있는 범위는 회차별로 정해져 있다. | 질의 1 (`logs/agent_q1_0.json`) · 질의 2 (`logs/agent_q2_0.json`) · 질의 3 (`logs/agent_q3_0.json`) |
| 새 출처 확인 | Gemma가 저장소 1개와 학술 결과 1개를 선택한다. 선택한 ID에서만 파일 목록, 후속 인용 또는 연관 DOI를 요청한다. 임의 사이트 내 코드 실행과 기기 제어 권한은 부여하지 않는다. | 출처 선택 (`logs/agent_follow_0.json`) · 파일 조회 (`logs/g10.json`) · 학술 조회 (`logs/g11.json`) |
| 근거 선정 | Gemma가 실제 결과 4건을 고른다. 그중 기존 V22 목록에 없던 URL 하나를 Qwen에 전달할 가설의 근거로 고른다. 같은 논문의 다른 URL이 포함될 수 있다. | 후보 선정 (`logs/agent_evidence_0.json`) · 최종 제안 (`logs/agent_decision_0.json`) |
| 실험으로 전달 | 별도 조사에서 확보한 ATPlace 훈련 후보 (`../../research/v22_external_models/atplace_cases.csv`) 중 1~8번의 집계만 제공한다. Gemma가 네 사례를 골라 [합성 실험](../study23.py)에 연결한다. 제안한 배치·컷 가설, 후보 한도, 외부 근거의 제목 일부를 Qwen에 전달한다. | [전달 데이터](decision.json) |

ATPlace는 앞선 조사에서 사람이 제공한 출처다. Gemma가 새로 찾은 URL과 분리해서 집계했다. 선택한 컷 한도 4개에는 연구 설계에서 정한 8개 기준점이 반드시 들어간다. 후보 한도는 Qwen에게 주는 참고값이며 실제 실행 한도는 Qwen 규칙과 후속 정책에 달려 있다. 모델은 검색된 제목·초록·설명·파일명에서 가설을 만든다. 논문 전문 분석, 새로 발견한 자료의 자동 학습 승인, 실제 개선의 입증은 이 단계의 범위에 들어가지 않는다.

## 도구 구성과 공정성

* [Google Gemma 4 12B IT QAT](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/tree/29d097773436b69ff9feafd636ab4cf873786537)의 텍스트용 GGUF를 [llama.cpp b13810](https://github.com/ggml-org/llama.cpp/releases/tag/b13810)으로 실행한다. 모델 API는 로컬 루프백에 일시적으로만 바인딩한다. 서버를 중지한 뒤 Qwen에 GPU를 넘긴다.
* [SearXNG 소스](https://github.com/searxng/searxng/tree/66aa12c6f5fa1a76d4be1918c6c1cd296f18a749)를 전용 폴더에서 불러온다. [metasearch.py](metasearch.py)가 Bing·Yahoo·Mojeek·Brave 4개에 질의한다. 실제로 채택된 응답 엔진만 [요약](summary.json)에 별도로 기재한다.
* [catalog23.py](catalog23.py)에서 GitHub·Hugging Face·OpenAlex·DataCite·Crossref·Zenodo의 전용 검색기를 제공한다. 실제 선택한 도구는 각 로그의 tool 필드로 확인한다. Local Deep Research 웹앱은 설치하지 않았다. [gemma23.py](gemma23.py)에서 JSON 출력 형식과 호출 횟수를 통제하는 자체 에이전트를 사용했다.
* 고정 질의 대조군도 같은 도구와 호출 한도 안에서 9건의 탐색과 2건의 후속 조회를 실행한다. 고정 방식은 첫 번째로 조회 가능한 저장소와 논문을 따라간다. 한 호출에서 저장하는 결과는 최대 10건이다. 조회 실패·빈 결과도 한 번으로 센다. 인터넷 상황, 실제 응답 길이, 토큰 수와 경과 시간은 서로 다르다.
* 검색에 내보내는 정보는 공개 기술 키워드로 제한한다. 공급받은 상세 배치나 시스템 경로를 검색 요청에 넣지 않는다. 결과는 신뢰하지 않는 자료로 처리한다. 파일명과 라이선스 힌트는 데이터 사용 권한 확인을 대체할 수 없다.
* [audit.json](audit.json)의 어휘 기반 필터는 관련 주제의 대략적인 분포를 보여 준다. 검색 URL 수에는 도메인 중복, 관련성이 낮은 자료, 서로 다른 DOI의 같은 연구가 포함될 수 있다. 실제 AI 기여 여부는 후속 대조 실험과 함께 판단한다.

## 재현과 검증

다음 명령은 프로젝트 루트에서 실행한다. --deep은 모델 파일까지 다시 해시한다. 저장한 요청과 응답을 재검사하는 과정에서는 원격 API 요청 및 모델 실행을 차단한다.

~~~powershell
. .\rdl_v23\env.ps1
& $rt -B -X utf8 .\rdl_v23\external\test_tools23.py
& $rt -B -X utf8 .\rdl_v23\external\verify23.py --deep
~~~

새 검색 실험은 이 폴더와 같은 깊이의 별도 빈 실험 폴더에서 실행한다. Python 파일들과 sx.yml, runtime-lock.json, sx_install.json을 복사한 후 기존 저장 기록이 없는 상태에서 아래와 같이 구동한다. 모델 원본, 라이브러리와 서버가 해당 폴더에 종속된다. 약 10GB의 저장 공간이 필요하다. 설치에는 pip를 쓸 수 있는 Python, 검색에는 프로젝트의 Windows 64비트 Python 3.12가 필요하다.

~~~powershell
. .\rdl_v23\env.ps1
$copy = '.\rdl_v23\external_repeat'
& $gpu -B -X utf8 "$copy\install23.py"
& $rt -B -X utf8 "$copy\gemma23.py"
& $rt -B -X utf8 "$copy\verify23.py" --deep --seal
~~~

같은 디렉터리의 완성된 결과는 재사용한다. 모델 입력과 검색 요청이 기존 기록과 다르면 중지한다. 웹 결과는 변할 수 있으므로 새 검색의 자료 수와 생성 문장이 동일할 필요는 없다. [검색 비교](summary.json)의 query_seconds_sum은 병렬 실행한 개별 조회 시간의 합이다.

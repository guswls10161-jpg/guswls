# 연구실 전체 실험 기록

> 아래 명령은 과거 버전과 원시 자료를 포함한 연구실 환경용이다. GitHub 배포본은 팀 실행 안내 (`../README.md`)를 사용한다.

## 원래 실험 절차

[결과 요약](README.md) · [방법과 평가 기준](METHOD.md) · [검색](external/README.md) · [Qwen](qwen/README.md) · [HEM](hem/README.md)

프로젝트 루트 `ASK2027_RDL_Lab`의 Windows PowerShell에서 실행한다. 실행된 실험을 확인하려면 저장된 원본과 모델을 그대로 두고 아래 **검산**을 사용한다. 현재 폴더는 같은 결과를 덮어써서 재학습하는 구조가 아니다.

## 한 문제를 처음부터 다시 풀기

~~~powershell
. .\rdl_v23\env.ps1
Invoke-RdlCheck23 "$V23Root\demo23.py" small_1
~~~

기존 입력 CSV·YAML부터 배정, 물리 배선, HEM 컷 선택, 수리 증명, 기하 검증과 정수 재검산까지 새로 실행한다. 고정한 Qwen 제안과 가중치를 사용하므로 다시 검색하거나 훈련할 필요가 없다. 기존 경로나 증명을 복사하지 않는다. 결과는 매번 다른 `demo/<실행시각>/full/<문제>/`에 저장한다. `small_1`을 `large_3` 등 다른 공개 인스턴스 이름으로 변경할 수 있다. 이 단독 실행은 성능표의 동시 비교와 분리한다.

## 1. 인터넷과 GPU 없이 기존 실험 검산

~~~powershell
.\rdl_v23\recheck.ps1
~~~

- 검색과 응답의 해시, 원본 데이터 분리, 물리 경로, DPO의 선호쌍과 학습 가중치, HEM 수치 미분 및 학습 기록, 동결된 배포값과 측정 파일을 확인한다. 기존 검산 기록은 파일 해시를 다시 계산해 일치할 때만 재사용한다. 전체 증명 수치까지 재계산하려면 `-Deep`을 사용한다. 보호 폴더의 대용량 파일 대조를 건너뛰려면 `-SkipArchive`를 지정한다.
- 실행은 파생 CSV·보고서와 검산 기록을 V23 안에 다시 쓴다. 증명 원본이나 과거 버전은 편집하지 않는다. 세부 단계와 오류는 실행 기록 (`logs/steps.jsonl`)을 확인한다. Python의 검산용 assert를 끄는 `-O` 옵션은 사용하지 않는다.
- 압축한 배선 9개는 V23_routes.zip (`results/V23_routes.zip`), 표준 파일 해시는 [package.json](results/package.json)에 있다. 제출용 파일명과 추가 서류는 실제 제출 공지에 맞춰 별도 확인한다. 결과표에서 채택한 인스턴스별 시간은 [V23 공개 결과](results/public_v23.csv)에 있다.

### 부분 검산 예시

~~~powershell
. .\rdl_v23\env.ps1
Invoke-RdlCheck23 "$V23Root\verify23.py" geometry
Invoke-RdlCheck23 "$V23Root\validation23.py"
Invoke-RdlCheck23 "$V23Root\evaluate23.py" freeze
Invoke-RdlCheck23 "$V23Root\verify23.py" official --deep
Invoke-RdlCheck23 "$V23Root\metrics23.py" official fresh transfer scale
Invoke-RdlCheck23 "$V23Root\analysis23.py"
Invoke-RdlCheck23 "$V23Root\report23.py"
~~~

## 2. 사용 환경

- Windows 64비트, 기존 V2의 Python 3.12.10, NumPy 2.3.5, SciPy 1.18.1, HiGHS 1.16.1을 사용했다. GPU 환경은 Python 3.11.18, PyTorch 2.11.0+cu128, Transformers 4.56.2, safetensors 0.6.2다. 필요한 경우 `RDL_GPU_PYTHON` 환경 변수에 같은 패키지를 갖춘 Python 경로를 지정한다.
- env.ps1 (`env.ps1`)은 CPU·GPU 인터프리터, 스레드 수, 임시 경로와 캐시를 설정한다. 원본 데이터, V17 기하·검산 엔진과 기존 DLL, V20 배선기 및 컷 생성기, V21·V22 규칙, 이전 Qwen 가중치와 Adam 상태, 외부 모델 자료가 필요하다. 기존 폴더에 DLL을 새로 만들지 않는다.
- [protect.py](protect.py)는 V2~V22와 최고점 경로, 공개 원본의 파일 목록과 내용 해시를 비교한다. `record`는 새 실험 직전 한 번만 사용한다. 보호 목록이 이미 있으면 중단한다.
- [모델 배포 잠금](models/locked23.json)은 양쪽의 체크포인트·제안·확률·선호쌍, HEM 모델, 평가 코드, 입력 메타데이터 등 핵심 파일의 해시를 묶는다. `evaluate23.py freeze`를 다시 실행하면 기존 잠금과 같은지 확인한다. 추가 진단·시각화는 배포값을 바꾸지 않는다.

## 3. 원본부터 새로 실험할 때

현재 실험은 남기고 동일한 구조로 복제한 별도 작업공간에 V23 소스와 계획만 둔다. `rdl_v23`이라는 디렉터리 이름과 부모 폴더의 참조 구조를 유지한다. 기존 측정 파일이 남아 있으면 복구 가능한 단계는 재사용하고 내용이 다르면 멈춘다. 실행시간이 달라지면 학습 대상 선호쌍이나 모델도 바뀔 수 있다.

1. 기존 V2~V22 환경과 공개 데이터, 이전 연구 경로를 읽기 전용으로 준비한다. V23 코드, `engine/`, `study.json`, `amendment.json`, `ablation.json`과 하위 모듈 소스를 사용한다. `protect.py record`로 해당 환경의 보호 목록을 만든다.
2. [주 검색](external/README.md)과 [후속 검색](external/followup/README.md)처럼 온라인으로 자료를 수집하거나, 동일한 검색을 재현할 때는 검증이 끝난 `external/`과 `atplace/`를 복사한다. 수집된 설계 파일의 내용과 사용 조건을 검토한다. 새 웹 검색 결과는 원 실험과 다를 수 있다.
3. [HEM 실행 절차](hem/README.md)에 따라 HEM을 새로 훈련하거나, 검증된 `hem/`을 복사해 그대로 고정한다. Qwen은 새 결과 폴더 없이 소스 파일만 준비한다. 고정한 원자료, 이전 모델, 새 학습 상태를 구분한다.
4. 아래 순서를 사용한다. `inputs23.py public`은 배정과 20회 예비 시도만 준비한다. 본 배선 비교는 `routers23.py public`이 양쪽에 1,500회 한도를 적용한다.

~~~powershell
. .\rdl_v23\env.ps1
Invoke-RdlCheck23 "$V23Root\source23.py"
Invoke-RdlCheck23 "$V23Root\inputs23.py" public 4
Invoke-RdlCheck23 "$V23Root\routers23.py" public 3
Invoke-RdlCheck23 "$V23Root\verify23.py" geometry
Invoke-RdlCheck23 "$V23Root\contest23.py"
Invoke-RdlCheck23 "$V23Root\cohort23.py" test 4
Invoke-RdlCheck23 "$V23Root\routers23.py" test 3
Invoke-RdlCheck23 "$V23Root\transfer23.py" prepare
Invoke-RdlCheck23 "$V23Root\scale23.py" prepare
Invoke-RdlGpu23 "$V23Root\qwen\run23.py" 0 --nogemma
Invoke-RdlCheck23 "$V23Root\qwen\heldrace23.py" --plan
Invoke-RdlCheck23 "$V23Root\suite23.py"
Invoke-RdlCheck23 "$V23Root\anchor23.py"
~~~

5. [pipeline23.py](pipeline23.py)가 `enrich23.py`로 48+20개씩 두 경로·두 회차를 만들고 `qwen/extend23.py`로 각 회차를 학습한다. 두 경로는 따로 갱신한다. GPU 작업은 하나씩 실행하며 다른 경로의 CPU 검산과 일부 겹친다. 선호쌍이 하나도 없으면 학습을 중단한다.
6. [suite23.py](suite23.py)가 배포를 잠근 후 공개, 신규, 외부 좌표, 추가 중형과 고정 후보 진단을 실행한다. 정상 완료된 문제는 디스크에서 재사용한다. 완료 파일 전 단계에서 중단된 증명 폴더는 V23 안에 별도 이름으로 보존한 뒤 재실행한다. 재개한 경우 동시 출발 편차와 측정값을 확인한다.
7. [anchor23.py](anchor23.py)는 공개 비교 뒤 관측한 V21 고정과 V21+HEM의 작은 시간 차이를 확인하기 위한 사후 진단이다. 두 방식은 문제별로 세 프로세스씩, 나머지 네 대조 방식은 한 프로세스씩 같은 시점에 출발시킨다. 원래 14개 방식의 측정에 합치지 않는다. 새로 훈련한 경우 아래 명령으로 추가 진단을 처음 저장하고 최종 재검산을 진행한다.

~~~powershell
$q = Join-Path $V23Root qwen
foreach ($n in 1,2) {
    Invoke-RdlCheck23 "$q\weights23.py" $n --commit
    Invoke-RdlCheck23 "$q\weights23.py" $n --nogemma --commit
    Invoke-RdlCheck23 "$q\lineage23.py" $n --commit
    Invoke-RdlCheck23 "$q\lineage23.py" $n --nogemma --commit
}
Invoke-RdlCheck23 "$q\compare23.py" 2 --rank --commit
Invoke-RdlCheck23 "$q\attribution23.py" --commit
.\rdl_v23\recheck.ps1
~~~

## 4. 이번 실행에서 보존한 예외

- 첫 훈련 점검 (`logs/blind2check.txt`)에서 GPU Python 3.11과 CPU Python 3.12의 실수 합산 방식 차이가 가중치 마지막 자리에 영향을 줬다. [검산기](qwen/audit23.py)는 실수 재현에 한해 상대 5×10⁻¹³과 절대 10⁻¹⁴의 허용 오차를 쓴다. 파일 해시, 기록 수, 문자열, 정수 일치는 유지했다. 재시도 (`logs/blind2retry.log`)에서 2차 갱신을 완료했다.
- 검색기의 거절·재조회와 HEM 초기 시행착오는 각 모듈 README에 남겼다. [학습 수정 기록](amendment.json)은 대조군의 직접 합성 48개에서 선호쌍이 없었던 문제를 설명한다. 수정 후에도 무효 배선이나 증명 실패를 좋은 결과로 대체하지 않았다.

# 정밀 배선과 독립 검산

[진입점](gateway.py)은 현재 작업의 좌표 CSV 두 파일과 YAML 한 파일로 계산을 시작한다. 원본에서 얻은 배선이 물리 검산을 통과하면 바로 최적성 증명을 시도한다. 새 작업에서는 별도의 전략 점수나 비교용 첫 배선을 만들지 않는다.

## 배선 성공과 최적성 확인

1. [정밀 엔진](kernel/worker.py)이 입력 해시를 기록하고 길이 구간을 분할한다. 선형계획 하한을 계산한 뒤 정수계획으로 C4와 전선별 목표 비용을 배정한다. 이 단계의 목표는 실제 경로가 생겨야 배선 비용으로 인정할 수 있다.
2. 배선기는 네 층의 경로를 만들고 선간 거리, 비아 간격, 단자 연결, C4 밀도, 그룹별 길이 편차, 층별 길이 제한을 확인한다. 유효하면 `public/raw/<board>/receipt.json`에 입력과 배정, 경로, 물리 검산 기록을 연결한다.
3. [증명 단계](kernel/phases.py)는 분기, 열 생성과 유효 부등식으로 더 저렴한 배선이 남아 있는지 검사한다. 기판 규모와 생성 시드로 고르는 컷 평가 규칙은 탐색 순서를 정한다. 별도 프로세스가 구간의 전체 범위, 정수 쌍대 하한, 분기와 경로를 다시 검사한다. 비용을 `a + b√2`로 나타낸 두 정수로 비교한다.
4. 최종 경로와 증명의 비용이 같고 더 싼 격자 비용을 모두 배제해야 최적성을 표시한다. 일반 실행에서는 증명 시간 초과 등으로 확인이 끝나지 않아도 검산된 배선을 보존한다. 이 경우 결과의 `proof`는 비어 있다.

## 실패할 때만 여는 복구 절차

- **배정을 만들지 못한 경우** [제한 구간 탐색](kernel/narrow.py)이 입력 세 파일로 다시 시작한다. 초기 탐색의 분할 파일을 읽지 않는다. 가능한 길이 구간 하나를 고르고, 후보 반경을 벗어났더라도 비용 조건을 만족하는 C4를 추가한다. 후보 비용 폭은 50, 200, 1100 순이며 각 정수계획은 60초로 제한한다. 처음 얻은 실행 가능한 배정을 사용한다. 한 구간에서 얻은 하한은 기판 전체의 하한으로 쓸 수 없다.
- **세 전선이 충돌하는 경우** [탐지기](kernel/motif.py)는 4 µm 격자에서 각 층에 양의 길이 직선 구간 하나를 쓰는 배정을 검사한다. 출발선과 도착선이 8 µm 떨어지고, 같은 방향 세 구간이 완전히 포개지며, 각 전선의 대각 이동이 8칸이고 축 이동이 진행 거리보다 8칸 짧을 때만 판정한다. 판정은 고정된 단자와 전선별 길이에 한정된다. 실제 배선 과정에서 단자와 길이가 그대로이고 해당 전선의 실패가 반복될 때만 재시도를 줄인다. 같은 그룹에 속하고 길이 편차 제한이 없는 두 전선의 C4를 교환한 뒤 총비용과 전체 경로를 다시 검산한다.
- **배정이 그대로인 경우** 이미 실패한 같은 물리 배선을 다시 실행하지 않는다. [복구 작업](kernel/recovery_worker.py)은 사용할 계획을 `recovery.json`의 `plan`에 기록한다. 검산된 경로가 아직 없으면 [고정 단자 경로 복구](primary/intervene.py)로 넘긴다. 변경된 계획은 원본 배정 파일과 분리된다.

복구 결과는 검산을 통과해도 전역 증명을 부여하지 않는다. 불완전한 결과의 미연결 목록과 이어서 작업할 배정은 별도로 보존한다. `motif.json`에는 원래 계획의 SHA-256과 입력 신호 순서 기준의 0부터 시작하는 전선 번호가 들어 있다. `raw_failure.json`은 최초 배선 실패, `recovery.json`은 복구 방식과 검산 결과, `repair.json`은 추가 경로 복구가 실행된 경우의 결과다.

## 재현 명령

RDL Studio 루트에서 PowerShell을 연다. 한 기판의 기본 배선과 복구를 실행하려면 다음 명령을 쓴다. 작업 기록은 `runtime/proofs` 아래에 남는다.

```powershell
$py = ".\runtime\python\python.exe"
& $py -B -s -X utf8 -m routing solve samples/small_1
```

공개 아홉 기판을 엄격 모드로 재현할 때는 매번 새 작업 폴더를 만든다. 엄격 모드는 최초 배선, 증명, 재검산 중 하나라도 실패하면 중단한다. 대회 배포본의 `ASK_competition` 폴더는 독립 검산과 채점에 사용한다.

```powershell
$py = ".\runtime\python\python.exe"
$data = Read-Host "대회 원본 ASK_competition 폴더 경로"
$dest = Join-Path $PWD ("runtime\validation_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
$jobs = Join-Path $dest "jobs"
& $py -B -s -X utf8 -m precision.benchmark --inputs samples --jobs $jobs --workers 3
if ($LASTEXITCODE) { throw "배선 또는 증명 실패" }
& $py -B -s -X utf8 -m precision.audit_cli --jobs $jobs --inputs $data --report "$dest\score.json"
if ($LASTEXITCODE) { throw "독립 검산 실패" }
& $py -B -s -X utf8 -m precision.audit_negative --job "$jobs\small_1" --report "$dest\tamper.json"
if ($LASTEXITCODE) { throw "변조 검사 실패" }
```

[독립 검산](audit_cli.py)은 입력이 대회 원본과 바이트 단위로 일치하는지 확인하고, 최종 경로의 비용과 증명의 하한을 재검산한다. 아홉 건이 모두 통과한 뒤에만 주최 측 `solution/summary.json`을 연다. 비용은 소수점 넷째 자리로 반올림하고 규모별 세 문제의 평균에 각각 20%, 30%, 50%의 가중치를 적용한다. 결과는 JSON과 CSV에 저장한다. [변조 검사](audit_negative.py)는 임시 사본에서 잘못된 경로, 바뀐 하한, 누락된 분기, 잘못된 배정과 호출 수를 검사한다.

## 이전 작업 기록

이전 두 전략 비교 방식으로 생성된 작업은 `decision.json`과 `primary.json`을 함께 보관한다. 독립 검산기는 해당 형식을 자동으로 식별하고 당시 전략 선택과 배정, 두 경로의 비용 및 최종 선택까지 확인한다. `--require-qwen`은 이전 기록에서 세 번의 추론 기록을 요구할 때만 사용한다. 새 형식은 `verification_recovery`로 기록하며, 실행하지 않은 전략의 점수나 호출 수를 채워 넣지 않는다.

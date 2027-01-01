# RDL Studio 웹 화면

평소에는 상위 폴더의 실행 도구를 쓰면 됩니다. 서버가 `out/`의 화면과 같은 주소의 `/api`를 함께 제공합니다. 팀원 PC에 Node.js는 필요 없습니다. HTML을 직접 열면 초대 세션과 API에 연결되지 않습니다.

## 수정할 위치

| 작업 | 파일 또는 폴더 |
| --- | --- |
| 첫 화면, 메뉴, 프로젝트 선택과 상태 갱신 | `src/app/page.tsx`, `src/workspace/useWorkspace.ts`, `src/workspace/useProjectSync.ts` |
| 배선도 확대, 전선 선택, 영역 표시 | `src/board/RouteCanvas.tsx`, `geometry.ts`, `renderLayers.ts` |
| 메시지와 첨부, 복구 제안, 학습 동의 화면 | `src/chat/` |
| 실행 전 경로와 복구 결과 비교, 단계별 검증 근거, 실행 기록 | `src/results/`, `src/data/results.ts` |
| 모델 안내, 기록 복구, 공통 대화창 | `src/dialogs/`, `src/shared/` |
| 서버 요청, 응답 형식 | `src/data/client.ts`, `src/data/contracts.ts` |

서버가 계산한 유효성, 검증 여부, 최적성 격차가 모두 조건을 충족해야 화면에 ‘검증된 최적해’로 표시합니다. 이번 계산에서 증명한 해는 미해결 분기가 없고 목적함수와 전역 하한이 일치하는지도 확인합니다. ‘검증 기록’은 원본 계산의 단계별 근거와 실행 기록을 보여 줍니다.

새 복구 제안과 비교에는 `pipeline: "verification_recovery"`가 포함됩니다. ‘복구 비교’에서 실행 전 경로와 사용자 제안, 도우미 제안의 결과를 확인할 수 있습니다. 학습 동의는 매번 선택하며 검증된 개선만 대상입니다. 이전 방식으로 끝난 비교는 기록에서 열 수 있습니다. 실행하지 않은 옛 제안은 의견을 다시 보내야 합니다.

## 화면을 수정한 뒤

Node.js 24와 npm이 있는 개발 PC에서 이 폴더를 열고 실행합니다.

```sh
npm ci --no-audit --no-fund
npm test
npm run build
npm run check:export
```

`npm test`는 타입, 전선 선택, 최적해 표시와 요청 형식을 검사합니다. 빌드 후 `out/` 전체를 한 번에 배포합니다. `node tests/checkStaticBuild.cjs`로 개발 패키지 없이도 첫 화면의 스크립트, 스타일, 로컬 글꼴이 빠졌는지 확인할 수 있습니다.

별도 브라우저 점검은 개발 환경에서 Playwright를 사용할 수 있을 때 `node tests/recoveryView.cjs`로 실행합니다. 설치된 브라우저를 쓰려면 `RDL_TEST_CHROME`에 실행 파일의 경로를 지정합니다. 정적 빌드와 가상의 기판 응답만 사용해 복구 비교, 학습 동의, 이전 기록, 최적해 근거와 모바일 화면을 점검합니다. 실제 서비스에는 접속하지 않습니다.

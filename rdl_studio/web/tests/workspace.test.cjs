const assert = require("node:assert/strict");
const test = require("node:test");
const { geometry, marked, nearest, screen, at } = require("../.next/checks/board/geometry.js");
const { validatedProof, resultName, findResult, total, isRecovery, choiceLabel, stepLabel } =
  require("../.next/checks/data/results.js");
const { json, ServerError } = require("../.next/checks/data/client.js");

test("최적해 표시는 유효성, 증명 검증, 격차 0을 모두 요구한다", () => {
  const proof = { verified: true, gap: 0 };
  const best = { valid: true, proof };
  assert.equal(validatedProof(best), proof);
  assert.equal(resultName(best), "검증된 최적해");
  assert.equal(validatedProof({ ...best, valid: false }), null);
  assert.equal(validatedProof({ ...best, proof: { verified: false, gap: 0 } }), null);
  assert.equal(validatedProof({ ...best, proof: { ...proof, gap: 0.01 } }), null);
  assert.equal(resultName({ valid: true }), "현재 최선해");
});

test("이번 계산의 최적해는 미해결 분기가 없고 배선비용이 하한과 일치해야 한다", () => {
  const proof = { archived: false, verified: true, gap: 0, unresolved: 0, objective: 100, lower_bound: 100 };
  const result = { valid: true, objective: 100, proof };
  assert.equal(validatedProof(result), proof);
  for (const edit of [{ unresolved: 1 }, { lower_bound: 99 }, { objective: 99 }])
    assert.equal(validatedProof({ ...result, proof: { ...proof, ...edit } }), null);
  assert.equal(validatedProof({ ...result, objective: 101 }), null);
});

test("기본 배선, 보관한 해, 전문가 실험 결과를 분리한다", () => {
  const project = { best: {}, reference: {}, experiments: [{ id: "trial", results: [{}, {}, {}] }] };
  assert.equal(findResult(project, "best"), project.best);
  assert.equal(findResult(project, "reference"), project.reference);
  assert.equal(findResult(project, "trial-1"), project.experiments[0].results[1]);
});

test("복구 비교는 실행 전 경로를 쓰고 Qwen을 실제 사용한 제안만 구분한다", () => {
  const current = { pipeline: "verification_recovery" };
  assert.equal(isRecovery(current), true);
  assert.equal(isRecovery({}), false);
  assert.equal(choiceLabel(current, 0), "실행 전 배선");
  assert.equal(choiceLabel(current, 1), "사용자 제안");
  assert.equal(choiceLabel(current, 2), "복구 제안");
  for (const source of ["memory", "rules"])
    assert.equal(choiceLabel({ ...current, report: { source } }, 2), "복구 제안");
  assert.equal(choiceLabel({ ...current, report: { source: "qwen" } }, 2), "Qwen 제안");
  assert.equal(choiceLabel({}, 0), "기본 배선");
  assert.equal(choiceLabel({}, 2), "AI 대안");
});

test("기록 식별자가 겹쳐도 지정한 회차의 배선을 선택한다", () => {
  const old = { id: "old", results: [{ valid: false }] };
  const run = { id: "old-retry", results: [{ valid: true }] };
  const project = { experiments: [old, run] };
  assert.equal(findResult(project, "old-retry-0"), run.results[0]);
  assert.equal(findResult(project, "old-0"), old.results[0]);
});

test("미연결이 없어도 검산에 실패하면 완성 또는 최적해로 표시하지 않는다", () => {
  const invalid = { valid: false, missing: [], proof: { verified: true, gap: 0 } };
  assert.equal(resultName(invalid), "검산 보류");
  assert.equal(validatedProof(invalid), null);
  assert.equal(stepLabel({ status: "Optimal" }), "해당 단계 최적");
  assert.equal(stepLabel({ status: "needs_repair" }), "복구 필요");
  assert.equal(stepLabel({ status: "입력 확인" }), "입력 확인");
});

test("표시한 층만 선택하되 길이는 전체 층에서 합산한다", () => {
  const path = {
    netname: "CLK",
    m1: [[0, 0], [5, 0]],
    m2: [[5, 0], [5, 30]],
    m3: [[5, 30], [8, 34]],
    m4: [[8, 34], [8, 40]],
  };
  const { rows, segments, lengths } = geometry([path], ["m2"], {}, []);
  assert.equal(rows.length, 1);
  assert.equal(total(path), 46);
  assert.equal(lengths.get("CLK"), 46);
  assert.deepEqual(nearest([5, 15], segments, 1), { name: "CLK", layer: "m2" });
  assert.equal(nearest([8, 40], segments, 1), null);
  const points = [[1, 10], [8, 12]];
  assert.deepEqual(marked({ kind: "box", points }, segments, 1), ["CLK"]);
  assert.deepEqual(marked({ kind: "brush", points }, segments, 1), ["CLK"]);
});

test("화면 좌표에서 기판 좌표로 되돌릴 수 있다", () => {
  const point = [23, 16];
  const camera = { x: 10, y: 300, scale: 2.5 };
  assert.deepEqual(at(screen(point, camera), camera), point);
});

test("의견 전송은 같은 주소의 API로 보내고 초대 오류를 구분한다", async (t) => {
  const form = new FormData();
  form.set("text", "검토해 주세요");
  t.mock.method(global, "fetch", async (url, options) => {
    assert.equal(url, "/api/messages");
    assert.equal(options.method, "POST");
    assert.equal(options.headers["X-RDL"], "studio");
    assert.equal(options.body, form);
    return Response.json({ detail: "초대 필요" }, { status: 403 });
  });
  await assert.rejects(json("/api/messages", form), (error) =>
    error instanceof ServerError && error.status === 403 && error.message === "초대 필요"
  );
});

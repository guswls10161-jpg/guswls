// Optional browser smoke test against the exported bundle. All HTTP is intercepted in memory.
// Run with Playwright on the Node search path and RDL_TEST_CHROME set to a local browser binary.
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const { chromium } = require("playwright");
const root = path.resolve(__dirname, "../out");
const origin = "https://rdl.test.invalid";
const pipeline = "verification_recovery";
const time = 1800000000000;
const plan = {
  pipeline, id: "review", expert: "priority", ai: "fixed", focus: [], region: null,
  report: { source: "rules", verified: false, message: "단자를 고정하고 경로를 재검토합니다." },
};
const reference = {
  mode: "baseline", valid: false, objective: null, length: 125, bends: 0, missing: ["G1_2"],
  seconds: 0, calls: 0, checks: [],
};
const valid = { ...reference, mode: "fixed", valid: true, objective: 130, length: 130, missing: [], calls: 19 };
const experiment = {
  ...plan, seed: 151, at: time, before: reference, adopted: true, winner: 2,
  results: [reference, { ...reference, mode: "priority", calls: 17 }, valid],
  learning: { updated: true, reason: "개선 사례 반영", revision: 1 },
};
const legacy = {
  ...experiment, pipeline: undefined, id: "v1", at: time - 50000,
  learning: { updated: true, reason: "과거 정책 반영", revision: 8, delta: { priority: 0.1 } },
};
const fixture = {
  id: "fixture", status: "done", name: "배선 검증", kind: "sample", n: 2, count: 1, time,
  best: reference, reference: null, proposal: plan, turns: [], experiments: [], events: [],
  precision: {
    pipeline, status: "failed", summary: "배선을 재검토합니다.", elapsed_s: 2,
    steps: [
      { label: "입력 확인", status: "valid", valid: true, seconds: 0 },
      { label: "배선 검산", status: "needs_repair", reason: "경로 두 개가 겹칩니다.",
        valid: false, objective: 7419, missing: 1, calls: 5, seconds: 2 },
    ],
  },
  meta: { width: 608, height: 608, c4: [[0, 0], [152, 152]], groups: { G1: 2 },
    nets: [{ netname: "G1_1", x: 96, y: 96 }, { netname: "G1_2", x: 192, y: 192 }], rho: { M1: .2 }, sigma: {} },
};
const wire = { netname: "G1_1", m1: [[0, 0], [24, 24]], m2: [[24, 24], [48, 48]],
  m3: [[48, 48], [72, 72]], m4: [[72, 72], [96, 96]] };

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.RDL_TEST_CHROME,
    headless: true,
    args: ["--disable-background-networking", "--disable-component-update", "--disable-gpu"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 920 }, serviceWorkers: "block" });
    const errors = [], submissions = [];
    let project = fixture, learning = true;
    page.on("pageerror", e => errors.push(e.message));
    page.setDefaultTimeout(5000);
    await page.route("**/*", async route => {
      const req = route.request();
      const url = new URL(req.url());
      if (url.origin !== origin) return route.abort();
      const key = url.pathname;
      if (key === "/api/status") return route.fulfill({ json: {
        cases: [project], samples: [], db: "sqlite",
        advisor: { model: "배선 도우미", revision: 1, qwen: "off", repair_learning: learning, continual: { samples: 1 } },
        modes: { priority: "우선 배선", fixed: "단자 고정" },
      } });
      if (key === "/api/cases/fixture") return route.fulfill({ json: project });
      if (key === "/api/cases/fixture/routes") return route.fulfill({ json: [wire] });
      if (key === "/api/cases/fixture/compare/review") {
        submissions.push({ learn: url.searchParams.get("learn"), method: req.method(), header: req.headers()["x-rdl"] });
        project = { ...fixture, proposal: null, best: valid, experiments: [legacy, experiment],
          time: time + 1, count: 2 };
        return route.fulfill({ json: { id: project.id } });
      }
      const local = path.resolve(root, "." + (key === "/" ? "/index.html" : key));
      if (!local.startsWith(root + path.sep) || !fs.existsSync(local)) return route.fulfill({ status: 404 });
      return route.fulfill({ path: local });
    });
    const open = async () => {
      await page.goto(origin);
      await page.getByText("설계 검토", { exact: true }).waitFor();
    };
    const click = async (text) => page.getByRole("button", { name: text, exact: true }).click();
    const snapshot = async name => {
      if (process.env.RDL_WEB_SHOTS) {
        await page.evaluate(() => document.fonts.ready);
        await page.screenshot({ path: path.join(process.env.RDL_WEB_SHOTS, name + ".png") });
      }
    };
    const text = () => page.locator(".right").innerText();
    await open();
    await snapshot("proposal");
    assert.match(await text(), /검산 전 복구 제안/);
    assert.doesNotMatch(await text(), /GraphSAGE|AI 대안|Qwen 제안/);
    await click("검증 과정 보기");
    assert.match(await text(), /경로 두 개가 겹칩니다/);
    assert.doesNotMatch(await text(), /7,419/);
    await click("설계 검토");
    const consent = page.locator(".consent input");
    assert.equal(await consent.isChecked(), false);
    await consent.check();
    await click("현재 배선과 비교·검산");
    await page.locator(".right").getByText("현재 최선해", { exact: true }).waitFor();
    assert.deepEqual(submissions, [{ learn: "true", method: "POST", header: "studio" }]);
    await page.locator(".tabs button").nth(1).click();
    assert.match(await text(), /실행 전 배선/);
    assert.match(await text(), /복구 제안 채택/);
    await snapshot("results");
    await page.locator(".pickEx select").selectOption("0");
    assert.match(await text(), /이전 비교 기록/);
    assert.match(await text(), /AI 대안/);
    await click("학습 기록 보기");
    assert.match(await page.getByRole("dialog").innerText(), /과거 정책 반영/);
    await page.keyboard.press("Escape");
    learning = false;
    project = fixture;
    await open();
    assert.match(await text(), /학습은 중지되어 있습니다/);
    assert.equal(await consent.count(), 0);
    assert.equal(await page.getByRole("button", { name: "현재 배선과 비교·검산" }).isEnabled(), true);
    await click("현재 배선과 비교·검산");
    await page.locator(".right").getByText("현재 최선해", { exact: true }).waitFor();
    assert.deepEqual(submissions[1], { learn: "false", method: "POST", header: "studio" });
    learning = true;
    project = { ...fixture, proposal: { ...plan, pipeline: undefined } };
    await open();
    assert.match(await text(), /이전 방식으로 받은 제안/);
    assert.equal(await consent.count(), 0);
    project = { ...fixture, proposal: null, best: { ...valid, proof: {
      verified: true, gap: 0, archived: false, objective: 130, lower_bound: 130, unresolved: 0,
      input_sha: "fixture", route_sha: "fixture", source: "모의 검산",
    } }, precision: { ...fixture.precision, status: "proved", summary: "전역 하한과 일치합니다." } };
    await open();
    await click("최적성 검증 근거 보기");
    assert.match(await page.getByRole("dialog").innerText(), /전역 하한과 일치합니다/);
    await page.keyboard.press("Escape");
    await page.setViewportSize({ width: 390, height: 844 });
    await snapshot("mobile");
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    assert.deepEqual(errors, []);
    console.log("Passed isolated recovery, consent, history, proof and mobile layout checks.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error.message); process.exitCode = 1; });

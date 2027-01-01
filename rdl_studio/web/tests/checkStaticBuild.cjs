// Intentionally uses only Node built-ins so a release can be checked after packaging.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");

const root = path.resolve(__dirname, "../out");
const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
assert.match(html, /<html lang="ko"/);
assert.match(html, /RDL Studio/);
const assets = new Set();
for (const [, url] of html.matchAll(/(?:src|href)="([^"]+)"/g)) {
  if (url.startsWith("data:")) continue;
  assert.ok(/^\/(?!\/)/.test(url), "Expected same-origin UI asset: " + url);
  assets.add(url.split("?")[0]);
}
assert.ok([...assets].some((url) => url.endsWith(".js")), "No application scripts");
assert.ok([...assets].some((url) => url.endsWith(".css")), "No stylesheets");
for (const url of assets) {
  const file = path.join(root, url);
  assert.ok(fs.statSync(file).size > 0, "Empty asset: " + url);
  if (url.endsWith(".css")) {
    const css = fs.readFileSync(file, "utf8");
    for (const [, font] of css.matchAll(/url\(["']?(\/[^"')]+\.woff2)["']?\)/g)) {
      assets.add(font);
    }
  }
}
assert.ok([...assets].some((url) => url.endsWith(".woff2")), "Missing local fonts");
console.log("Checked index.html and " + assets.size + " local assets.");

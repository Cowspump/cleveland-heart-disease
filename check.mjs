import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage();
  page.on("pageerror", console.error);
  await page.goto("http://127.0.0.1:5173");
  await page.waitForSelector("strong", { timeout: 5000 });
  for (const width of [1440, 768, 390]) {
    await page.setViewportSize({ width, height: 900 });
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
  }
  const result = page.locator("strong").first();
  assert.equal(await result.textContent(), "Class 0");
  await page.locator("input[type=range]").last().press("ArrowRight");
  assert.equal(await result.textContent(), "Class 1");
  await page.locator("aside .predict").click();
  assert.match(await page.locator("dialog[open]").innerText(), /Class 1/);
  await page.locator("dialog button").click();
  assert.match(await page.locator(".reason").innerText(), /Major vessels/);
  await page.getByText("Reset", { exact: false }).click();
  assert.equal(await result.textContent(), "Class 0");
  await page.locator("#case").selectOption("153");
  assert.equal(await result.textContent(), "Class 1");

  const verification = await page.evaluate(async () => {
    const { evaluate, explain } = await import("/src/model.js");
    const { cases, models } = await (
      await fetch("/src/cleveland-model.json?rawdata")
    ).json();
    let maxError = 0;
    for (const model of models) {
      const reference = evaluate(model, cases[0].x);
      cases.forEach((c, i) => {
        const now = evaluate(model, c.x);
        const { rows, initial, final } = explain(now, reference);
        maxError = Math.max(
          maxError,
          Math.abs(initial + rows.reduce((s, r) => s + r.delta, 0) - final),
          ...now.prob.map((v, j) => Math.abs(v - model.probabilities[i][j])),
        );
      });
    }
    return [models.length * cases.length, maxError];
  });
  console.log(verification);
  assert.equal(verification[0], 122);
  assert(verification[1] < 1e-12);
  await page.getByRole("button", { name: /Tuned/ }).click();
  assert.equal(
    await page.locator(".stats strong").first().innerText(),
    "38 / 61",
  );
  await page.locator("input[type=checkbox]").check();
  assert(await page.locator("input[type=range]").last().isDisabled());
  await page.locator("aside summary").click();
  assert.equal(await page.locator("aside tbody tr").count(), 15);
  console.log("OK");
} finally {
  await browser.close();
}

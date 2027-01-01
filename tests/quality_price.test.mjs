import assert from "node:assert/strict";
import { copyFile, mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { withDashboard } from "../scripts/dashboard_page.mjs";

const tied = ["brave", "brave-llmcontext", "parallel", "perplexity", "linkup", "you"];
const engines = ["ultimate", ...tied, "google", "bing", "exa"];
const news = [...engines, "keenable-realtime", "exa-lite", "parallel-fast", "parallel-turbo",
  "perplexity-fast", "tavily", "firecrawl", "tinyfish", "kagi", "jina", "context", "deepseek",
  "octen", "seltz", "yep", "sofya"];
const rows = [
  ...engines.map((engine) => ({
    ts: "2026-12-29T12:00:00Z", bench: "legal", engine, num_scored: 10,
    recall: engine === "ultimate" ? 0.8 : engine === "exa" ? 1 : 0.64,
  })),
  { ts: "2026-12-30T12:00:00Z", bench: "legal", engine: "bing", num_scored: 0, recall: 0 },
  ...["2026-12-30", "2027-01-01"].flatMap((day) => news.map((engine) => ({
    ts: `${day}T12:00:00Z`, bench: "news", engine, num_scored: 10, ndcg: 1,
  }))),
];

async function dashboard(t, use) {
  const site = await mkdtemp(join(tmpdir(), "needle-"));
  t.after(() => rm(site, { recursive: true, force: true }));
  await copyFile(new URL("../dashboard/index.html", import.meta.url), join(site, "index.html"));
  await mkdir(join(site, "data"));
  await writeFile(join(site, "data/history.jsonl"), rows.map((r) => JSON.stringify(r)).join("\n"));
  await withDashboard(site, { now: "2027-01-01T13:00:00Z" }, async (page) => {
    const card = page.locator("#card-quality-price");
    await card.getByRole("tab", { name: "Legal" }).click();
    await use(page, card);
  });
}

test("tied engines stay selectable at the measured tick, including on phones", (t) =>
  dashboard(t, async (page, card) => {
    for (const width of [1200, 390]) {
      await page.setViewportSize({ width, height: 850 });
      await card.scrollIntoViewIfNeeded();
      const tick = await card.getByText("80%", { exact: true }).getAttribute("y");
      for (const engine of tied) {
        const hit = card.locator(`[data-engine="${engine}"] .qp-hit`);
        await hit.hover();
        assert.equal(await card.locator(".qp-node.is-hot").getAttribute("data-engine"), engine);
        assert.ok(Math.abs(Number(await hit.getAttribute("cy")) - Number(tick)) < 0.01);
      }
    }
  }));

test("the selected vertical controls dates, bounds and empty exports", (t) =>
  dashboard(t, async (page, card) => {
    const sub = await card.locator(".sub").innerText();
    assert.match(sub, /Dec 29.*Dec 29/);
    const top = Number(await card.locator('[data-engine="exa"] .qp-hit').getAttribute("cy"));
    const tick = async (value) => Number(await card.getByText(value, { exact: true }).getAttribute("y"));
    assert.ok(Math.abs(top - (await tick("120%") + await tick("130%")) / 2) < 0.01);
    await card.getByRole("tab", { name: "Finance" }).click();
    assert.match(await card.innerText(), /no .*finance/i);
    assert.equal(await card.evaluate((c) => cardRows(c)), null);
    assert.equal(await card.locator("svg[role=img]").count(), 0);
    await card.getByRole("tab", { name: "News" }).click();
    assert.equal(await card.locator(".qp-node").count(), news.length - 1);
  }));

test("a full phone row still exposes every tied engine", (t) =>
  dashboard(t, async (page, card) => {
    await page.setViewportSize({ width: 390, height: 850 });
    await card.getByRole("tab", { name: "News" }).click();
    const cluster = card.getByLabel(/brave-llmcontext/).filter({ hasText: /^6$/ });
    await cluster.focus();
    const names = await card.locator(".qp-tip .name").allTextContents();
    assert.deepEqual(names.sort(), ["brave", "brave-llmcontext", "linkup", "parallel-advanced", "perplexity", "you"]);
  }));

test("entry plans and lowest prices agree with the export, table and copied link", (t) =>
  dashboard(t, async (page, card) => {
    const bing = card.locator('[data-engine="bing"] .qp-hit');
    const tick = (label) => card.getByText(label, { exact: true }).getAttribute("x");
    assert.equal(await bing.getAttribute("cx"), await tick("$4"));
    await bing.hover();
    assert.match(await card.locator(".qp-tip").innerText(), /Developer.*\$40\/mo/);
    const md = await card.evaluate((c) => rowsToMarkdown(cardRows(c)));
    assert.match(md, /entry price \(PAYG or starter\)/i);
    assert.match(md, /Serper Starter.*\$50/);
    await card.getByRole("button", { name: "lowest tier" }).click();
    const price = await page.locator("#prices-table tr").filter({ hasText: "bing/searchapi" })
      .locator(".num").innerText();
    assert.equal(await bing.getAttribute("cx"), await tick(price.replace(/\.00$/, "")));
    await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
    await card.getByTitle("Copy a direct link to this chart").click();
    const url = await page.evaluate(() => navigator.clipboard.readText());
    await page.goto("about:blank");
    await page.goto(url);
    await card.locator(".qp-node").first().waitFor();
    assert.equal(await card.locator('[aria-selected="true"]').innerText(), "Legal");
    assert.equal(await card.locator('[aria-pressed="true"]').innerText(), "lowest tier");
    await page.goto(new URL("#card-quality-price", url).href);
    await card.getByRole("tab", { name: "Overall", selected: true }).waitFor();
    assert.match(await card.locator('[aria-pressed="true"]').innerText(), /entry price/i);
  }));

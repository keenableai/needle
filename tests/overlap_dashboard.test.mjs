import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { chromium } from "playwright-core";

const dashboard = await readFile(new URL("../dashboard/index.html", import.meta.url));
const engines = ["brave", "exa", "exa-lite"];
const history = ["2026-11-01", "2026-11-04"].flatMap((ts) =>
  engines.map((engine) => JSON.stringify({ ts, engine, bench: "news" })),
).join("\n");
const overlap = [
  ["brave", "exa", 401],
  ["brave", "exa-lite", 404],
  ["exa", "exa-lite", 970],
].map(([a, b, count]) => ({
  a, b, num_suspect: count, num_queries: 1000, low_shared_urls: 0,
  shared_urls: count, union_urls: 1000,
}));

test("both overlap footers rank exact scores only when provider metadata loads", async () => {
  const browser = await chromium.launch();
  try {
    for (const familiesAvailable of [true, false]) {
      const page = await browser.newPage();
      await page.route("**/*", (route) => {
        const { origin, pathname } = new URL(route.request().url());
        if (origin !== "https://needle.test") return route.abort();
        switch (pathname) {
          case "/":
            return route.fulfill({ contentType: "text/html", body: dashboard });
          case "/data/history.jsonl":
            return route.fulfill({ body: history });
          case "/data/independence.json":
            return route.fulfill({ json: { all: { overlap } } });
          case "/data/families.json":
            if (familiesAvailable) return route.fulfill({ json: { "exa-lite": "exa" } });
        }
        return route.fulfill({ status: 404 });
      });
      await page.goto("https://needle.test");
      for (const [tab, id, note] of [
        ["suspicious sharing", "lowshared", "of queries share suspiciously"],
        ["URL intersection", "urlshare", "of pooled URLs shared"],
      ]) {
        await page.getByRole("tab", { name: tab }).click();
        const footer = page.locator(`#${id}-pair`);
        const table = page.locator(`#${id}-table`);
        const basePair = table.locator('td[title^="brave ∩ exa:"]');
        await basePair.waitFor();
        const expected = familiesAvailable ? "highest across providers · brave × exa-lite 40%" : "";
        assert.equal(await footer.innerText(), expected);
        await basePair.hover();
        assert.equal(await footer.innerText(), `brave × exa — 40% ${note}`);
        await table.locator('td[title^="exa ∩ exa-lite:"]').hover();
        assert.equal(await footer.innerText(), `exa × exa-lite — 97% ${note}`);
        await page.getByRole("tab", { name: tab }).hover();
        assert.equal(await footer.innerText(), expected);
      }
      await page.close();
    }
  } finally {
    await browser.close();
  }
});

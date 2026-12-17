// Open a demo page in headless Chrome and run its #selftest (every voice,
// every evaluation sentence). Prints the summary JSON.
//
//   node darian_jp/web/headless.mjs artifacts/web/darian-ja.html|http://... [chrome]
//
// Uses the DevTools protocol over Node's built-in WebSocket, so timings are
// real (no virtual time). Nothing leaves the machine: the page is a local file.
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const arg = process.argv[2];
const page = (/^https?:/.test(arg) ? arg : pathToFileURL(resolve(arg)).href) + "#selftest";
const chrome = process.argv[3] || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const profile = mkdtempSync(join(tmpdir(), "darian-chrome-"));
const proc = spawn(chrome, [
  "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
  `--user-data-dir=${profile}`, "--remote-debugging-port=0", "about:blank",
], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
try {
  const portFile = join(profile, "DevToolsActivePort");
  for (let i = 0; i < 200 && !existsSync(portFile); i++) await sleep(50);
  const port = readFileSync(portFile, "utf8").split("\n")[0];
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r, { once: true }));
  let id = 0;
  const pending = new Map();
  ws.addEventListener("message", (e) => {
    const m = JSON.parse(e.data);
    if (pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  });
  const send = (method, params = {}) => new Promise((r) => { pending.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  await send("Page.navigate", { url: page });
  let text = null;
  for (let i = 0; i < 600 && !text; i++) {
    await sleep(100);
    const r = await send("Runtime.evaluate", { expression: "document.getElementById('selftest')?.textContent ?? null", returnByValue: true });
    text = r.result?.result?.value ?? null;
  }
  const version = await send("Browser.getVersion");
  console.log(JSON.stringify({ browser: version.result?.product, result: text && !text.startsWith("ERROR") ? JSON.parse(text) : text }));
  ws.close();
} finally {
  proc.kill();
  await sleep(200);
  rmSync(profile, { recursive: true, force: true });
}

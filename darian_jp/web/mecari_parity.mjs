// Run Google Mecari's WebAssembly build in Node and convert texts with g2p.mjs.
//   node darian_jp/web/mecari_parity.mjs MECARI_DIR texts.json > symbols.json
// texts.json is a JSON list of strings; the output lists {text, symbols, error}.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { textToSymbols } from "./g2p.mjs";
import { loadMecari } from "./mecari.mjs";

const dir = resolve(process.argv[2]);
const texts = JSON.parse(readFileSync(process.argv[3], "utf-8"));
const factory = createRequire(import.meta.url)(join(dir, "mecari_wasm_wrapper.js"));
const t0 = performance.now();
const mecari = await loadMecari({
  base: dir + "/",
  factory,
  model: new Uint8Array(readFileSync(join(dir, "mecari_prons_pitch.bin.xz"))),
});
const loadMs = performance.now() - t0;
const t1 = performance.now();
const out = texts.map((text) => {
  try {
    return { text, symbols: textToSymbols(text, mecari.analyze).symbols };
  } catch (e) {
    return { text, symbols: null, error: String(e.message || e) };
  }
});
console.log(JSON.stringify({ load_ms: loadMs, g2p_ms: performance.now() - t1, results: out }));

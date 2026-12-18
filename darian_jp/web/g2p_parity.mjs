// Node side of darian_jp.web.g2p_parity: convert recorded Mecari analyses with g2p.mjs.
import { readFileSync } from "node:fs";
import { textToSymbols } from "./g2p.mjs";

const { cases, analyses } = JSON.parse(readFileSync(process.argv[2], "utf-8"));
const analyze = (text) => {
  if (!(text in analyses)) throw new Error(`no recorded analysis for ${JSON.stringify(text)}`);
  return analyses[text];
};
const mismatches = [];
let same = 0;
for (const { text, expected } of cases) {
  let got = null;
  let error = null;
  try {
    got = textToSymbols(text, analyze).symbols;
  } catch (e) {
    error = String(e.message || e);
  }
  if (got === expected) same++;
  else mismatches.push({ text, expected, got, error });
}
console.log(JSON.stringify({ cases: cases.length, same, mismatches }));

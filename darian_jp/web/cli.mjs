// Node command line for a Japanese engine .wasm, with the output formats of
// the native darian-ja program (darian/japanese_cli.h):
//
//   node darian_jp/web/cli.mjs engine.wasm [--dump | --dump-frames | --raw | --bench]
//        [--speed X] [--pause X] [--seed N] [--fset NAME] [--phonemes SYMBOLS]
//
// Without --phonemes each line of standard input is one utterance. --bench
// prints startup_ms, then per line: audio_s render_ms realtime_x (wall clock).
import { readFileSync, writeSync } from "node:fs";
import { JapaneseEngine, pcm16 } from "./engine.mjs";

const args = process.argv.slice(2);
const opts = {};
let mode = "raw", text = null, path = null;
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === "--dump") mode = "dump";
  else if (a === "--dump-frames") mode = "frames";
  else if (a === "--raw") mode = "raw";
  else if (a === "--bench") mode = "bench";
  else if (a === "--speed") opts.speed = Number(args[++i]);
  else if (a === "--pause") opts.pause = Number(args[++i]);
  else if (a === "--seed") opts.seed = Number(args[++i]);
  else if (a === "--fset") opts.fset = args[++i];
  else if (a === "--phonemes") text = args[++i];
  else if (!path) path = a;
  else { console.error("usage: cli.mjs engine.wasm [--dump|--dump-frames|--raw|--bench] ..."); process.exit(2); }
}

const t0 = performance.now();
const engine = await JapaneseEngine.load(readFileSync(path));
const out = (s) => writeSync(1, s);
if (mode === "bench") out(`startup_ms\t${(performance.now() - t0).toFixed(3)}\naudio_s\trender_ms\trealtime_x\n`);
const lines = text !== null ? [text] : readFileSync(0, "utf8").split("\n").filter((l) => l.trim());
for (const line of lines) {
  try {
    if (mode === "dump" || mode === "frames") {
      const f = engine.plan(line, opts);
      out(JSON.stringify(engine.details(f, mode === "frames")) + "\n");
    } else if (mode === "bench") {
      const r = engine.synthesize(line, opts);
      const s = r.audio.length / engine.rate;
      out(`${s.toFixed(5)}\t${r.totalMs.toFixed(4)}\t${(s / (r.totalMs / 1000)).toFixed(2)}\n`);
    } else {
      const { audio } = engine.synthesize(line, opts);
      const pcm = new Int16Array(audio.length);
      for (let i = 0; i < audio.length; i++) pcm[i] = pcm16(audio[i]);
      out(new Uint8Array(pcm.buffer));
    }
  } catch (e) {
    console.error(e.message);
    process.exit(1);
  }
}

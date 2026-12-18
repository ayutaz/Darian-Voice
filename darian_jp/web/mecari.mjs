// Load Google Mecari's WebAssembly build (https://github.com/google/mecari, Apache-2.0)
// with the prons_pitch model and expose analyze(text) in the shape g2p.mjs expects.
//
//   const mecari = await loadMecari({ base: "mecari/", onProgress: (done, total) => ... });
//   const { symbols } = textToSymbols("こんにちは。", mecari.analyze);
//
// In a browser the glue script is added with a <script> tag (it defines loadMecariWasm);
// pass ``factory`` to use an already loaded one (e.g. require() in Node).

const MODEL_ID = "prons_pitch";
const CHUNK = 1 << 20;

function addScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error(`Mecari の読み込みに失敗しました: ${src}`));
    document.head.append(s);
  });
}

async function* chunks(source, onProgress) {
  if (source instanceof Uint8Array) {
    for (let i = 0; i < source.length; i += CHUNK) {
      yield source.subarray(i, i + CHUNK);
      onProgress?.(Math.min(i + CHUNK, source.length), source.length);
    }
    return;
  }
  const response = await fetch(source);
  if (!response.ok) throw new Error(`Mecari のモデルを取得できません: ${source} (${response.status})`);
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  let done = 0;
  for (;;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    done += value.length;
    yield value;
    onProgress?.(done, total);
  }
}

export async function loadMecari({ base = "mecari/", model, factory, onProgress } = {}) {
  if (!factory) {
    if (typeof globalThis.loadMecariWasm !== "function") await addScript(`${base}mecari_wasm_wrapper.js`);
    factory = globalThis.loadMecariWasm;
  }
  const M = await factory({ locateFile: (file) => `${base}${file}` });
  const check = (status, what) => {
    if (!status.ok) throw new Error(`${what}: ${status.message}`);
  };
  const decoder = new M.StreamingXzDecompressor();
  for await (const chunk of chunks(model ?? `${base}mecari_prons_pitch.bin.xz`, onProgress)) {
    const ptr = M.AllocBuffer(chunk.length);
    try {
      M.HEAPU8.set(chunk, ptr);
      check(decoder.feedChunkPtr(ptr, chunk.length), "Mecari モデルの展開");
    } finally {
      M.FreeBuffer(ptr);
    }
  }
  const engine = new M.MecariWebDemoEngine();
  check(engine.loadModelFromDecompressor(MODEL_ID, decoder), "Mecari モデルの読み込み");
  decoder.delete();
  const special = (pron) => M.MecariWebDemoEngine.isSpecialPronunciation(pron);

  function analyze(text) {
    const r = engine.analyze(MODEL_ID, text);
    try {
      if (!r.ok) throw new Error(`Mecari: ${r.status.message}`);
      const v = r.value;
      try {
        const tokens = [];
        const list = v.tokens;
        for (let i = 0; i < list.size(); i++) {
          const t = list.get(i);
          const parts = [];
          const ps = t.pronParts;
          for (let j = 0; j < ps.size(); j++) {
            const p = ps.get(j);
            parts.push({
              pron: p.pronunciation, isSpecial: special(p.pronunciation),
              hasAccent: p.hasAccent, phraseStart: p.phraseStart, accentType: p.accentType,
            });
          }
          ps.delete();
          t.delete();
          tokens.push({ parts });
        }
        list.delete();
        return { text, hasPitchAccent: v.hasPitchAccent, tokens };
      } finally {
        v.delete();
      }
    } finally {
      r.delete();
    }
  }
  return { analyze, module: M };
}

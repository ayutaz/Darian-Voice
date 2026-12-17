// Japanese Darian engine (phoneme input) on WebAssembly, for browsers and Node.
//
// The .wasm is darian/speech.h + darian/japanese.h with one voice compiled in
// (python -m darian_jp.web). It needs only Math.* from JavaScript.
//
//   const engine = await JapaneseEngine.load(wasmBytes);
//   const {audio, frames} = engine.synthesize("^ k o [ N n i ch i w a $");   // Float32Array, 24 kHz
//
// Input is a prosody symbol string (darian_jp.frontend.prosody), not text.

export const RATE = 24000;
export const FEATURE_SETS = ["phone", "accent", "mora", "full"];

const MATH = {
  exp: Math.exp, log: Math.log, sin: Math.sin, cos: Math.cos, tanh: Math.tanh,
  log1p: Math.log1p, expm1: Math.expm1, expf: Math.exp, logf: Math.log,
  sinf: Math.sin, cosf: Math.cos, expm1f: Math.expm1,
};

export class JapaneseEngine {
  static async load(bytes) {
    const { instance } = await WebAssembly.instantiate(bytes, { env: MATH });
    return new JapaneseEngine(instance.exports);
  }

  constructor(exports) {
    this.w = exports;
    if (exports.__wasm_call_ctors) exports.__wasm_call_ctors();
    exports.darian_start();
    this.seed = exports.darian_seed() >>> 0;
    this.fset = FEATURE_SETS[exports.darian_default_fset()];
    this.rate = exports.darian_rate();
    this.maxFrames = exports.darian_max_frames();
    this.notice = this.string(exports.darian_notice());
  }

  string(ptr) {
    const heap = new Uint8Array(this.w.memory.buffer);
    let end = ptr;
    while (heap[end]) end++;
    return new TextDecoder().decode(heap.subarray(ptr, end));
  }

  fail(status) {
    let text = this.string(this.w.darian_message(status));
    if (status === -1) text += ": " + this.string(this.w.darian_unknown());
    const error = new Error(text);
    error.status = status;
    throw error;
  }

  // Run the parser and the reader. Returns the frame count; the reader inputs
  // and output stay readable through details() until render().
  plan(symbols, { speed = 1, pause = 1, seed = this.seed, fset = this.fset } = {}) {
    const bytes = new TextEncoder().encode(symbols);
    if (bytes.length > this.w.darian_limit()) this.fail(-2);
    new Uint8Array(this.w.memory.buffer, this.w.darian_input(), bytes.length).set(bytes);
    const index = typeof fset === "number" ? fset : FEATURE_SETS.indexOf(fset);
    if (index < 0) this.fail(-3);
    const frames = this.w.darian_plan(bytes.length, speed, pause, seed >>> 0, index);
    if (frames < 0) this.fail(frames);
    return frames;
  }

  // Tokens, stress, the 36 features, the durations and, with reader, the
  // f x 85 reader frames (normalized) of the last plan().
  details(frames, reader = false) {
    const w = this.w, n = w.darian_count(), buf = w.memory.buffer;
    const ints = (p) => Array.from(new Int32Array(buf, p, n));
    const feat = new Float32Array(buf, w.darian_features(), n * 36);
    const out = {
      tokens: ints(w.darian_tokens()),
      stress: ints(w.darian_stress()),
      features: Array.from({ length: n }, (_, i) => Array.from(feat.subarray(i * 36, i * 36 + 36))),
      durations: ints(w.darian_durations()),
      frames,
    };
    if (reader) {
      const x = new Float32Array(buf, w.darian_frames(), frames * 85);
      out.reader = Array.from({ length: frames }, (_, i) => Array.from(x.subarray(i * 85, i * 85 + 85)));
    }
    return out;
  }

  // Vocode the last plan(). Returns a copy of the samples (peak 0.85).
  render() {
    const n = this.w.darian_render();
    if (n < 0) this.fail(n);
    return new Float32Array(this.w.memory.buffer, this.w.darian_audio(), n).slice();
  }

  synthesize(symbols, options = {}) {
    const t0 = performance.now();
    const frames = this.plan(symbols, options);
    const t1 = performance.now();
    const audio = this.render();
    const t2 = performance.now();
    return { audio, frames, readerMs: t1 - t0, vocoderMs: t2 - t1, totalMs: t2 - t0 };
  }
}

// 16-bit PCM mono WAV bytes.
export function wav(samples, rate = RATE) {
  const out = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (o, s) => [...s].forEach((c, i) => out.setUint8(o + i, c.charCodeAt(0)));
  text(0, "RIFF");
  out.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVEfmt ");
  out.setUint32(16, 16, true);
  out.setUint16(20, 1, true);
  out.setUint16(22, 1, true);
  out.setUint32(24, rate, true);
  out.setUint32(28, rate * 2, true);
  out.setUint16(32, 2, true);
  out.setUint16(34, 16, true);
  text(36, "data");
  out.setUint32(40, samples.length * 2, true);
  samples.forEach((v, i) => out.setInt16(44 + i * 2, pcm16(v), true));
  return new Uint8Array(out.buffer);
}

// The native CLI's rounding: lrint(clamp(x) * 32767).
export function pcm16(v) {
  const x = Math.fround(Math.max(-1, Math.min(1, v)) * 32767);
  const r = Math.round(x);
  return r - x === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

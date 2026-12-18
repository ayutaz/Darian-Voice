// Japanese text -> prosody symbols in the browser, from Google Mecari analyses.
//
// Port of the Python path used to train the published voices:
//   darian_jp.frontend.normalize (clean, sentences)
//   darian_jp.frontend.g2p.g2p(text, backend="mecari")
//   pymecari.phonemes.to_prosody_symbols(style="espnet", n_variants=False,
//                                         devoice=True, extended=True)
// pymecari is Apache-2.0 (https://github.com/ayutaz/pymecari); the mora table is
// Open JTalk's jpcommon_mora_list plus pyopenjtalk-plus additions.
//
// The Mecari analysis itself comes from a callback (the Mecari WebAssembly build
// in the page, or recorded pymecari results in tests):
//   analyze(text) -> {text, hasPitchAccent, tokens: [{parts: [
//       {pron, isSpecial, hasAccent, phraseStart, accentType}]}]}
//
//   const {symbols} = textToSymbols("こんにちは。", analyze, {devoice: true});

// ---------------------------------------------------------------- normalize

const SENTENCE_END = "。．！!？?\n";
const PRE = {
  "km²": "平方キロメートル", "cm²": "平方センチメートル", "m²": "平方メートル", "m³": "立方メートル",
  "½": "2分の1", "⅓": "3分の1", "¼": "4分の1", "¾": "4分の3",
};
const UNITS = {
  "km/h": "キロメートル毎時", km: "キロメートル", cm: "センチメートル", mm: "ミリメートル",
  kg: "キログラム", mg: "ミリグラム", ml: "ミリリットル", mL: "ミリリットル",
  GB: "ギガバイト", MB: "メガバイト", KB: "キロバイト", kB: "キロバイト", TB: "テラバイト",
  GHz: "ギガヘルツ", MHz: "メガヘルツ", kHz: "キロヘルツ", Hz: "ヘルツ",
  "%": "パーセント", "℃": "度", "°C": "度", m: "メートル", g: "グラム", L: "リットル",
};
const escape = (s) => s.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
const byLength = (keys) => [...keys].sort((a, b) => b.length - a.length);
const PERIOD = /(?<=[^\x00-\x7f])\.(?=\s|$)/g;
const UNIT = new RegExp(`(?<=\\d)\\s*(${byLength(Object.keys(UNITS)).map(escape).join("|")})(?![A-Za-z])`, "g");
const SEPARATOR = /(?<=\d),(?=\d{3}(?!\d))/g;
const DECIMAL = /(?<![\d.])(\d+)\.(\d+)(?![.\d])/g;
const CURRENCY = /[¥￥]\s*([\d,]+)/g;
const DOLLAR = /\$\s*([\d,.]+)/g;
const TIME = /(\d{1,2}):(\d{2})/g;
const KEEP = /^[\p{Lu}\p{Ll}\p{Lt}\p{Lm}\p{Lo}\p{Nd}\p{Nl}\p{No}\p{Zs}]$/u;
const PUNCT = new Set("、。，．,.！!？?・「」『』（）()[]【】〜~ー―‐-…:：;；\"'“”‘’");
const EXTRA = new Set("+=&#@*/<>");

export function clean(text) {
  for (const k of byLength(Object.keys(PRE))) text = text.split(k).join(PRE[k]);
  text = text.normalize("NFKC").replace(/\r/g, "\n").replace(/　/g, " ");
  text = text.replace(PERIOD, "。");
  text = text.replace(CURRENCY, (_, n) => n + "円");
  text = text.replace(DOLLAR, (_, n) => n + "ドル");
  text = text.replace(SEPARATOR, "");
  text = text.replace(TIME, (_, h, m) => (Number(m) === 0 ? `${Number(h)}時` : `${Number(h)}時${Number(m)}分`));
  text = text.replace(UNIT, (_, u) => UNITS[u]);
  text = text.replace(DECIMAL, (_, a, b) => `${a}点${[...b].map((c) => (c === "0" ? "ゼロ" : c)).join("")}`);
  const removed = [];
  let out = "";
  for (const c of text) {
    if (c === "\n" || PUNCT.has(c) || KEEP.test(c) || EXTRA.has(c)) out += c;
    else removed.push(c);
  }
  out = out.replace(/[ \t]+/g, " ").replace(/ *\n\s*/g, "\n").trim();
  return [out, removed];
}

export function sentences(text) {
  const parts = [];
  let buf = "";
  for (const c of text) {
    if (SENTENCE_END.includes(c)) {
      const body = buf.trim();
      const mark = "？?".includes(c) ? "?" : "！!".includes(c) ? "!" : "$";
      if (body) parts.push([body, mark]);
      else if (parts.length && mark !== "$") parts[parts.length - 1][1] = mark;
      buf = "";
    } else buf += c;
  }
  const body = buf.trim();
  if (body) parts.push([body, "$"]);
  return parts;
}

// ---------------------------------------------------------- mora -> phoneme

const T = (s) => s.split(" ");
const TABLE = Object.fromEntries(Object.entries({
  ア: "a", イ: "i", ウ: "u", エ: "e", オ: "o", ァ: "a", ィ: "i", ゥ: "u", ェ: "e", ォ: "o",
  イェ: "y e", ウィ: "w i", ウェ: "w e", ウォ: "w o",
  カ: "k a", キ: "k i", ク: "k u", ケ: "k e", コ: "k o", ヶ: "k e",
  キャ: "ky a", キュ: "ky u", キェ: "ky e", キョ: "ky o", クヮ: "kw a",
  ガ: "g a", ギ: "g i", グ: "g u", ゲ: "g e", ゴ: "g o",
  ギャ: "gy a", ギュ: "gy u", ギェ: "gy e", ギョ: "gy o", グヮ: "gw a",
  サ: "s a", シ: "sh i", ス: "s u", セ: "s e", ソ: "s o", スィ: "s i",
  シャ: "sh a", シュ: "sh u", シェ: "sh e", ショ: "sh o",
  ザ: "z a", ジ: "j i", ズ: "z u", ゼ: "z e", ゾ: "z o", ズィ: "z i",
  ジャ: "j a", ジュ: "j u", ジェ: "j e", ジョ: "j o",
  タ: "t a", チ: "ch i", ツ: "ts u", テ: "t e", ト: "t o",
  チャ: "ch a", チュ: "ch u", チェ: "ch e", チョ: "ch o",
  ツァ: "ts a", ツィ: "ts i", ツェ: "ts e", ツォ: "ts o", ティ: "t i", トゥ: "t u",
  テャ: "ty a", テュ: "ty u", テョ: "ty o",
  ダ: "d a", ヂ: "j i", ヅ: "z u", デ: "d e", ド: "d o", ディ: "d i", ドゥ: "d u",
  デャ: "dy a", デュ: "dy u", デョ: "dy o", ッ: "cl",
  ナ: "n a", ニ: "n i", ヌ: "n u", ネ: "n e", ノ: "n o",
  ニャ: "ny a", ニュ: "ny u", ニェ: "ny e", ニョ: "ny o",
  ハ: "h a", ヒ: "h i", フ: "f u", ヘ: "h e", ホ: "h o",
  ヒャ: "hy a", ヒュ: "hy u", ヒェ: "hy e", ヒョ: "hy o",
  ファ: "f a", フィ: "f i", フェ: "f e", フォ: "f o",
  バ: "b a", ビ: "b i", ブ: "b u", ベ: "b e", ボ: "b o",
  ビャ: "by a", ビュ: "by u", ビェ: "by e", ビョ: "by o",
  パ: "p a", ピ: "p i", プ: "p u", ペ: "p e", ポ: "p o",
  ピャ: "py a", ピュ: "py u", ピェ: "py e", ピョ: "py o",
  マ: "m a", ミ: "m i", ム: "m u", メ: "m e", モ: "m o",
  ミャ: "my a", ミュ: "my u", ミェ: "my e", ミョ: "my o",
  ヤ: "y a", ユ: "y u", ヨ: "y o", ャ: "y a", ュ: "y u", ョ: "y o",
  ラ: "r a", リ: "r i", ル: "r u", レ: "r e", ロ: "r o",
  リャ: "ry a", リュ: "ry u", リェ: "ry e", リョ: "ry o",
  ワ: "w a", ヮ: "w a", ヰ: "i", ヱ: "e", ヲ: "o", ン: "N",
  ヴ: "v u", ヴァ: "v a", ヴィ: "v i", ヴェ: "v e", ヴォ: "v o",
  ヴャ: "by a", ヴュ: "by u", ヴョ: "by o",
  // kana Mecari keeps but Open JTalk lacks (pymecari _KANA_ADDITIONS)
  ヵ: "k a", ヷ: "v a", ヸ: "v i", ヹ: "v e", ヺ: "v o",
  // pyopenjtalk-plus additions (pymecari extended=True)
  クァ: "kw a", クィ: "kw i", クゥ: "kw u", クェ: "kw e", クォ: "kw o",
  グァ: "gw a", グィ: "gw i", グゥ: "gw u", グェ: "gw e", グォ: "gw o",
  デェ: "dy e", シィ: "s i", フュ: "fy u", ヂャ: "j a", ヂュ: "j u", ヂョ: "j o",
}).map(([k, v]) => [k, T(v)]));

const LONG = "ー";
const PAUSE = "pau";
const YOON = new Set("ぁぃぅぇぉゎゃゅょァィゥェォヮャュョ");
const NO_YOON_AFTER = new Set([...YOON, ..."ーッンっん"]);
const VOICELESS = new Set(["k", "ky", "kw", "s", "sh", "t", "ty", "ch", "ts", "h", "hy", "f", "fy", "p", "py"]);
const VOWELS = new Set("aiueoAIUEO");

function isKana(ch) {
  const o = ch.codePointAt(0);
  return (o >= 0x3041 && o <= 0x3096) || (o >= 0x30a1 && o <= 0x30fa) || ch === LONG;
}

function toKatakana(text) {
  let out = "";
  for (const c of text) {
    const o = c.codePointAt(0);
    out += o >= 0x3041 && o <= 0x3096 ? String.fromCodePoint(o + 0x60) : c;
  }
  return out;
}

export function splitMoras(pron) {
  const chars = [...pron];
  const out = [];
  for (let i = 0; i < chars.length; ) {
    const ch = chars[i];
    if (!isKana(ch)) { i++; continue; }
    if (!NO_YOON_AFTER.has(ch) && i + 1 < chars.length && YOON.has(chars[i + 1])) {
      out.push(ch + chars[i + 1]);
      i += 2;
    } else {
      out.push(ch);
      i++;
    }
  }
  return out;
}

function moraPhonemes(mora, prev) {
  if (mora === LONG) return prev != null && prev !== PAUSE ? [prev] : [];
  if (TABLE[mora]) return TABLE[mora];
  return [...mora].flatMap((c) => TABLE[c] || []);
}

// ------------------------------------------------- analysis -> prosody marks

const isSpecialPron = (p) => p === "∅" || p === "*" || p.startsWith("sil");
const isPausePron = (p) => p.startsWith("sil") || p === "*";

function buildPhrases(result) {
  const phrases = [];
  let cur = null;
  let pendingPause = false;
  for (const token of result.tokens) {
    for (const part of token.parts) {
      const pron = part.pron;
      if (part.isSpecial || isSpecialPron(pron)) {
        if (isPausePron(pron)) {
          cur = null;
          pendingPause = phrases.length > 0;
        }
        continue;
      }
      const local = splitMoras(toKatakana(pron));
      if (!local.length) continue;
      let attach = cur !== null && cur.moras.length > 0 && YOON.has(local[0]);
      if (attach) {
        const last = [...cur.moras[cur.moras.length - 1]].pop();
        attach = isKana(last) && !NO_YOON_AFTER.has(last);
      }
      const startsPhrase = part.hasAccent && part.phraseStart && !attach;
      if (cur === null || startsPhrase) {
        cur = { moras: [], accent: 0, pauseBefore: pendingPause, anyAccent: false, unknownBefore: false };
        phrases.push(cur);
        pendingPause = false;
        attach = false;
      }
      const base = cur.moras.length;
      let first;
      if (attach) {
        cur.moras[cur.moras.length - 1] += local[0];
        cur.moras.push(...local.slice(1));
        first = base;
      } else {
        cur.moras.push(...local);
        first = base + 1;
      }
      if (!part.hasAccent) {
        if (cur.accent === 0) cur.unknownBefore = true;
        continue;
      }
      cur.anyAccent = true;
      const type = part.accentType || 0;
      if (type > 0 && type <= local.length && cur.accent === 0 && !cur.unknownBefore) cur.accent = first + type - 1;
    }
  }
  return phrases;
}

function moraProsody(result) {
  if (!result.hasPitchAccent) throw new Error("Mecari result without pitch accent (use the prons_pitch model)");
  const out = [];
  let prev = null;
  for (const phrase of buildPhrases(result)) {
    const count = phrase.moras.length;
    const known = phrase.anyAccent && !phrase.unknownBefore;
    const acc = known ? phrase.accent : 0;
    phrase.moras.forEach((mora, k) => {
      const i = k + 1;
      const phs = moraPhonemes(mora, i === 1 && phrase.pauseBefore ? null : prev);
      if (phs.length) prev = phs[phs.length - 1];
      out.push({
        phonemes: phs, a1: i - (acc || count), a2: i, a3: count - i + 1,
        pitch: known, pauseBefore: phrase.pauseBefore && i === 1,
      });
    });
  }
  return out;
}

function espnetMarks(m, a2Next, lastInMora) {
  if (m.a3 === 1 && a2Next === 1 && lastInMora) return ["#"];
  if (m.pitch && m.a1 === 0 && a2Next === m.a2 + 1) return ["]"];
  if (m.pitch && m.a2 === 1 && a2Next === m.a2 + 1) return ["["];
  return [];
}

function symbolsForMoras(seq) {
  const tokens = [];
  seq.forEach((m, k) => {
    if (m.pauseBefore && tokens.length) tokens.push("_");
    const hasNext = k + 1 < seq.length && !seq[k + 1].pauseBefore;
    const a2NextMora = hasNext ? seq[k + 1].a2 : -1;
    if (!m.phonemes.length) {
      tokens.push(...espnetMarks(m, a2NextMora, true));
      return;
    }
    m.phonemes.forEach((ph, j) => {
      tokens.push(ph);
      const last = j + 1 === m.phonemes.length;
      tokens.push(...espnetMarks(m, last ? a2NextMora : m.a2, last));
    });
  });
  return tokens;
}

export function questionMarker(text) {
  const s = text.trim();
  const ends = (...xs) => xs.some((x) => s.endsWith(x));
  if (ends("?!", "！？", "？！")) return "?!";
  if (ends("?.", "。？", "？。")) return "?.";
  if (ends("?~", "～？", "？～")) return "?~";
  if (ends("?", "？")) return "?";
  return "$";
}

export function devoiceVowels(tokens) {
  const out = [...tokens];
  const transparent = new Set(["[", "]", "#", "^"]);
  const neighbour = (start, step) => {
    for (let j = start + step; j >= 0 && j < out.length; j += step) if (!transparent.has(out[j])) return out[j];
    return null;
  };
  let lastDevoiced = null;
  let prevVowel = null;
  out.forEach((tok, i) => {
    if (!VOWELS.has(tok)) return;
    if (tok === "i" || tok === "u") {
      const prev = neighbour(i, -1);
      const next = neighbour(i, 1);
      const followsOk = next === null || VOICELESS.has(next) || ["cl", PAUSE, "_", "$"].includes(next);
      const consecutive = lastDevoiced !== null && lastDevoiced === prevVowel;
      if (VOICELESS.has(prev) && followsOk && !consecutive) {
        out[i] = tok.toUpperCase();
        lastDevoiced = i;
      }
    }
    prevVowel = i;
  });
  return out;
}

/** pymecari.phonemes.to_prosody_symbols(style="espnet", n_variants=False, devoice=True, extended=True). */
export function prosodySymbols(result) {
  return devoiceVowels(["^", ...symbolsForMoras(moraProsody(result)), questionMarker(result.text)]);
}

// ------------------------------------------------------------------- g2p

const ENDS = new Set(["^", "$", "?", "?!", "?.", "?~"]);
const DEVOICED = { A: "a", I: "i", U: "u", E: "e", O: "o" };

/** darian_jp.frontend.g2p.g2p(text, backend="mecari") followed by JapaneseVoice.symbols. */
export function textToSymbols(text, analyze, { devoice = true } = {}) {
  const [normalized, removed] = clean(text);
  const symbols = ["^"];
  const used = [];
  for (const [body, mark0] of sentences(normalized)) {
    let mark = mark0;
    const ending = { $: "。", "?": "？", "!": "！" }[mark];
    const seq = prosodySymbols(analyze(body + ending));
    const end = seq.length && ENDS.has(seq[seq.length - 1]) && seq[seq.length - 1] !== "^" ? seq[seq.length - 1] : "$";
    const inner = seq.filter((x) => !ENDS.has(x));
    if (!inner.some((s) => !["_", "#", "[", "]"].includes(s))) continue;
    if (end.startsWith("?") && mark === "$") mark = "?";
    if (symbols.length > 1) symbols.push({ $: ".", "?": "?", "!": "!" }[used[used.length - 1][1]]);
    symbols.push(...inner);
    used.push([body, mark]);
  }
  if (!used.length) throw new Error(`No pronounceable Japanese text: ${JSON.stringify(text)}`);
  symbols.push(used[used.length - 1][1]);
  const out = devoice ? symbols : symbols.map((s) => DEVOICED[s] || s);
  return { symbols: out.join(" "), normalized, sentences: used, removed };
}

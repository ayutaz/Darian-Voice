// WebAssembly entry of the Japanese engine (phoneme input).
//
// Built by darian_jp.web with clang --target=wasm32 -ffreestanding, no libc:
// the few C library functions speech.h and japanese.h need come from
// darian_jp/web/libc (string functions inline, transcendental math imported
// from JavaScript). The pipeline is the same speech.h code as the native
// Japanese build (darian_jp.native): one prosody symbol string is one reader
// pass, the vocoder noise is xorshift32 + Box-Muller with phase 0.31.
//
// Calling sequence (see engine.mjs):
//   darian_start()                         once: expand the weights
//   write UTF-8 symbols to darian_input(), at most darian_limit() bytes
//   darian_plan(bytes, speed, pause, seed, fset)   frames, or a negative status
//   darian_count/tokens/stress/features/durations/frames()   reader inputs and output
//   darian_render()                        samples in darian_audio(), or a negative status
#include "speech.h"

#ifndef DARIAN_JAPANESE
#error "engine.cc needs a Japanese voice.h (darian_jp.web)"
#endif

extern "C" {
// Compiler generated copies and clears land here; -mbulk-memory lowers the
// builtins to memory.copy and memory.fill.
void* memcpy(void* dst, const void* src, size_t n) { __builtin_memcpy(dst, src, n); return dst; }
void* memmove(void* dst, const void* src, size_t n) { __builtin_memmove(dst, src, n); return dst; }
void* memset(void* dst, int c, size_t n) { __builtin_memset(dst, c, n); return dst; }
}

static char input[65536];
static float pcm[F * 256];
static Phrase phrase;
static int planned = 0;

extern "C" {
void darian_start() { setup(); }
uint32_t darian_seed() { return Seed; }
int darian_default_fset() { return jp_fset; }
int darian_rate() { return 24000; }
int darian_max_frames() { return F; }
char* darian_input() { return input; }
int darian_limit() { return sizeof(input) - 1; }
const char* darian_notice() { return notice; }
const char* darian_message(int status) { return failure(status); }
const char* darian_unknown() { return utterance.unknown; }

int darian_plan(int bytes, double speed, double pause, uint32_t seed, int fset) {
    planned = 0;
    if (bytes < 0 || bytes > darian_limit()) return japanese::TOO_LONG;
    input[bytes] = 0;
    phrase = Phrase();
    int f = plan_phonemes(phrase, input, speed, pause, seed, fset < 0 ? jp_fset : fset);
    if (f > 0) planned = f;
    return f;
}

int darian_count() { return planned ? phrase.n : 0; }
const int* darian_tokens() { return phrase.t; }
const int* darian_stress() { return phrase.s; }
const int* darian_durations() { return phrase.l; }
const float* darian_features() { return phrase.feat; }
// Reader output (frames x 85, normalized), valid until darian_render().
const float* darian_frames() { return x; }

int darian_render() {
    if (!planned) return FRAMES_EXCEEDED;
    int f = planned;
    planned = 0;
    return voice_phonemes(phrase, f, pcm, countof(pcm));
}

float* darian_audio() { return pcm; }
}

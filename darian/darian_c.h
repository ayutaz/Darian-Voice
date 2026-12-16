/* C interface to a Darian voice built for phoneme input.
 *
 * Each library embeds exactly one voice (its weights are compiled in from
 * voice.h), so there is nothing to load at run time. Build one with
 *
 *     python -m darian_jp.native voice.bin libdarian-ja.a
 *
 * and link it with a C++ compiler driver (or add the C++ runtime and libm).
 *
 * The engine keeps its work buffers in static storage: calls are not
 * reentrant, and one process can only use one embedded voice. Use one thread
 * at a time (or a lock around darian_synthesize_phonemes).
 *
 * Input is a Japanese prosody symbol string such as
 *     "^ k o [ N n i ch i w a $"
 * (Open JTalk style phones with ^ $ ? ! . _ # [ ]; see darian/japanese.h).
 * Converting text to these symbols needs Open JTalk and its dictionary and is
 * not part of this library.
 */
#ifndef DARIAN_C_H
#define DARIAN_C_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DARIAN_SAMPLE_RATE 24000

enum {
    DARIAN_OK = 0,
    DARIAN_ERROR_SYMBOL = -1,    /* unknown prosody symbol */
    DARIAN_ERROR_LENGTH = -2,    /* more than 640 tokens */
    DARIAN_ERROR_FSET = -3,      /* feature set out of range */
    DARIAN_ERROR_FRAMES = -4,    /* longer than 2400 frames (25.6 s) */
    DARIAN_ERROR_CONTROL = -5,   /* speed outside 0.5..2 or pause outside 0..4 */
    DARIAN_ERROR_MEMORY = -7,
    DARIAN_ERROR_ARGUMENT = -8
};

typedef struct darian_engine darian_engine;

typedef struct {
    double speed;   /* 0.5..2, 1 = trained rate */
    double pause;   /* 0..4, scales pauses and boundaries */
    uint32_t seed;  /* vocoder noise seed */
    int fset;       /* -1 = the voice's feature set, else 0 phone, 1 accent, 2 mora, 3 full */
} darian_options;

typedef struct {
    float* samples; /* mono, DARIAN_SAMPLE_RATE Hz, peak normalized to 0.85 */
    int count;
} darian_audio;

/* Fill options with the defaults (speed 1, pause 1, embedded seed, voice fset). */
void darian_default_options(darian_options* options);

/* Unpack the embedded voice on first use (about 1 ms). Every handle refers to
 * the same embedded voice and the call does not fail. */
darian_engine* darian_create(void);

/* Synthesize one utterance. options may be NULL for the defaults. On success
 * returns DARIAN_OK and audio owns a malloc'd buffer; release it with
 * darian_free_audio. On failure audio is empty and a negative code is
 * returned. */
int darian_synthesize_phonemes(darian_engine* engine, const char* symbols,
                               const darian_options* options, darian_audio* audio);

void darian_free_audio(darian_audio* audio);

void darian_destroy(darian_engine* engine);

/* Readable message for a status code. */
const char* darian_error_message(int status);

#ifdef __cplusplus
}
#endif

#endif

// Minimal <math.h> for the freestanding wasm32 build of the Japanese engine.
// Transcendental functions are imported from JavaScript (Math.*, double
// precision; the f32 imports are rounded by WebAssembly on return). The rest
// map to WebAssembly instructions.
#pragma once
#include <stdint.h>

#define DARIAN_JS_MATH(name) __attribute__((import_module("env"), import_name(#name)))

extern "C" {
DARIAN_JS_MATH(exp) double exp(double);
DARIAN_JS_MATH(log) double log(double);
DARIAN_JS_MATH(sin) double sin(double);
DARIAN_JS_MATH(cos) double cos(double);
DARIAN_JS_MATH(tanh) double tanh(double);
DARIAN_JS_MATH(log1p) double log1p(double);
DARIAN_JS_MATH(expm1) double expm1(double);
DARIAN_JS_MATH(expf) float expf(float);
DARIAN_JS_MATH(logf) float logf(float);
DARIAN_JS_MATH(sinf) float sinf(float);
DARIAN_JS_MATH(cosf) float cosf(float);
DARIAN_JS_MATH(expm1f) float expm1f(float);

inline double sqrt(double x) { return __builtin_sqrt(x); }
inline float sqrtf(float x) { return __builtin_sqrtf(x); }
inline double fabs(double x) { return __builtin_fabs(x); }
inline float fabsf(float x) { return __builtin_fabsf(x); }
inline double fmax(double a, double b) { return __builtin_fmax(a, b); }
inline double fmin(double a, double b) { return __builtin_fmin(a, b); }
inline float rintf(float x) { return __builtin_nearbyintf(x); }  // round half to even
inline double floor(double x) { return __builtin_floor(x); }
inline double ceil(double x) { return __builtin_ceil(x); }

// x * 2^e, exact for normal results (the engine only scales fp16 mantissas).
inline float ldexpf(float x, int e) {
    while (e > 127) { x *= 0x1p127f; e -= 127; }
    while (e < -126) { x *= 0x1p-126f; e += 126; }
    uint32_t bits = uint32_t(e + 127) << 23;
    float scale;
    __builtin_memcpy(&scale, &bits, 4);
    return x * scale;
}
}

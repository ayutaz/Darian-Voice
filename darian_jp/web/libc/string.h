// Minimal <string.h> for the freestanding wasm32 build. memcpy, memmove and
// memset are defined in engine.cc (bulk memory instructions).
#pragma once
#include <stddef.h>

extern "C" {
void* memcpy(void* dst, const void* src, size_t n);
void* memmove(void* dst, const void* src, size_t n);
void* memset(void* dst, int c, size_t n);

inline size_t strlen(const char* s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}
inline int memcmp(const void* a, const void* b, size_t n) {
    auto p = (const unsigned char*)a, q = (const unsigned char*)b;
    for (size_t i = 0; i < n; i++)
        if (p[i] != q[i]) return p[i] - q[i];
    return 0;
}
inline int strcmp(const char* a, const char* b) {
    while (*a && *a == *b) a++, b++;
    return (unsigned char)*a - (unsigned char)*b;
}
inline char* strcpy(char* dst, const char* src) {
    char* d = dst;
    while ((*d++ = *src++)) {}
    return dst;
}
inline char* strcat(char* dst, const char* src) {
    strcpy(dst + strlen(dst), src);
    return dst;
}
inline const char* strchr(const char* s, int c) {
    for (;; s++) {
        if (*s == (char)c) return s;
        if (!*s) return nullptr;
    }
}
inline const char* strpbrk(const char* s, const char* set) {
    for (; *s; s++)
        if (strchr(set, *s)) return s;
    return nullptr;
}
inline size_t strspn(const char* s, const char* set) {
    size_t n = 0;
    while (s[n] && strchr(set, s[n])) n++;
    return n;
}
}

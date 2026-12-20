// Tweak - SIMD row kernels (x86-64/x86: AVX2, AVX; AArch64: NEON)
//
// Each kernel reproduces the scalar reference loops bit for bit (no fused
// multiply-add, strict IEEE), so the scalar fallback and every SIMD level
// produce identical output. A kernel processes whole vectors and returns the
// number of samples it produced; the caller finishes the tail with the scalar
// reference (a null pointer means "scalar only").
//
// Table lookups stay scalar on every level (a general 256-entry byte LUT has
// no cheap vector primitive; the 16-bit gather is the exception on AVX2).
//
// This header is included by translation units compiled with a fixed ISA
// (-mavx2, /arch:AVX2, ...). It must stay free of inline functions and C++
// library headers: the linker would otherwise be free to keep the wide-encoded
// copy of such a function for the whole binary.

#ifndef TWEAK_SIMD_H
#define TWEAK_SIMD_H

#include <stdint.h>
#include <stddef.h>

// Row kernels: process as many whole vectors as fit into one plane row and
// return how many samples they produced; the caller finishes the row with the
// scalar reference.
typedef int (*TweakLut16RowFn)(const uint16_t *src, const uint16_t *lut,
                               uint16_t *dst, int width);
typedef int (*TweakFloatAffineRowFn)(const float *src, float *dst, int width,
                                     float mul, float add, float lo,
                                     float hi);

// The scalar reference implementations, used directly on CPUs without SIMD
// and for the tail of every SIMD row.
void TweakLut8RowScalar(const uint8_t *src, const uint8_t *lut, uint8_t *dst,
                        int width);
void TweakLut16RowScalar(const uint16_t *src, const uint16_t *lut,
                         uint16_t *dst, int width);
void TweakFloatAffineRowScalar(const float *src, float *dst, int width,
                               float mul, float add, float lo, float hi);

struct TweakKernels {
    const char *name;
    TweakLut16RowFn lut16Row;             // may be null: scalar only
    TweakFloatAffineRowFn floatAffineRow; // may be null: scalar only
};

// Kernels for the best level the CPU supports.
const TweakKernels *TweakSelectKernels();

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
int TweakLut16RowAvx2(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                      int width);
int TweakFloatAffineRowAvx2(const float *src, float *dst, int width, float mul,
                            float add, float lo, float hi);
int TweakFloatAffineRowAvx(const float *src, float *dst, int width, float mul,
                           float add, float lo, float hi);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
int TweakFloatAffineRowNeon(const float *src, float *dst, int width, float mul,
                            float add, float lo, float hi);
#endif

#endif // TWEAK_SIMD_H
// Tweak - host-independent check: every SIMD kernel against the scalar
// reference loops, bit for bit (including tail widths).

#include "tweak_simd.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int gFailures = 0;

void fail(const char *what, int width, int variant) {
    std::printf("FAIL: %s (width=%d, variant=%d)\n", what, width, variant);
    ++gFailures;
}

void runLut16(const TweakKernels &k, int width, int variant) {
    std::mt19937 rng(5678u + width * 13 + variant);
    std::vector<uint16_t> src(width), ref(width), got(width);
    std::vector<uint16_t> lut(65538, 0); // two spare entries for the gather
    for (auto &v : src) v = static_cast<uint16_t>(rng());
    for (auto &v : lut) v = static_cast<uint16_t>(rng());

    TweakLut16RowScalar(src.data(), lut.data(), ref.data(), width);
    int done = 0;
    if (k.lut16Row) done = k.lut16Row(src.data(), lut.data(), got.data(), width);
    TweakLut16RowScalar(src.data() + done, lut.data(), got.data() + done,
                        width - done);
    if (done < 0 || done > width) fail("lut16 returned count out of range", width, variant);
    if (std::memcmp(ref.data(), got.data(), ref.size()) != 0) fail("lut16", width, variant);
}

void runFloatAffine(const TweakKernels &k, int width, int variant) {
    std::mt19937 rng(9012u + width * 17 + variant);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> src(width), ref(width), got(width);
    for (auto &v : src) v = dist(rng);
    const float mul = dist(rng), add = dist(rng);
    const float lo = -1.0f, hi = 1.0f;

    TweakFloatAffineRowScalar(src.data(), ref.data(), width, mul, add, lo, hi);
    int done = 0;
    if (k.floatAffineRow)
        done = k.floatAffineRow(src.data(), got.data(), width, mul, add, lo, hi);
    TweakFloatAffineRowScalar(src.data() + done, got.data() + done, width - done,
                              mul, add, lo, hi);
    if (done < 0 || done > width)
        fail("float affine returned count out of range", width, variant);
    if (std::memcmp(ref.data(), got.data(), ref.size()) != 0)
        fail("float affine", width, variant);
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const TweakKernels *k = TweakSelectKernels();
    std::printf("kernels: %s\n", k->name);

    for (int width = 0; width <= 200; ++width) {
        runLut16(*k, width, 0);
        runFloatAffine(*k, width, 0);
    }
    for (int width : {255, 256, 4095, 4096, 8192}) {
        runLut16(*k, width, 1);
        runFloatAffine(*k, width, 1);
    }

    if (gFailures == 0) std::printf("All kernel checks passed.\n");
    return gFailures == 0 ? 0 : 1;
}
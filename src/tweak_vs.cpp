// Tweak - VapourSynth API 4 front end (VapourSynthPluginInit2).
//
// Port of the legacy tweak filter (tweak.c / tweak.cpp) to the current
// VapourSynth API: map* property access, createVideoFilter with explicit
// dependencies, VSVideoFormat by value. Luma/brightness/contrast run through
// precomputed LUTs (integer) or float affine math (float); the hue/saturation
// rotation is delegated to the built-in std plugin (ShufflePlanes + Expr),
// exactly like adjust.py. Row work is dispatched through the SIMD kernels
// selected at runtime (see tweak_simd.h); everything stays bit-for-bit
// identical to the scalar reference loops.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "tweak_simd.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double toRadians(double degrees) noexcept {
    return degrees * kPi / 180.0;
}

template <typename T>
inline T clampVal(T v, T lo, T hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int roundAndClampInt(double val, int lo, int hi) noexcept {
    const double rounded = std::floor(val + 0.5);
    if (rounded <= static_cast<double>(lo)) return lo;
    if (rounded >= static_cast<double>(hi)) return hi;
    return static_cast<int>(rounded);
}

// Compute piecewise-linear gain multiplier for normalized position x in [0, 1].
// Safe for numLuma >= 1 (no out-of-bounds read, no division by zero).
inline double evalLumaCurveMult(double x,
                                const std::vector<double> &lumaAdjust) noexcept {
    const size_t n = lumaAdjust.size();
    if (n == 0) return 1.0;
    if (n == 1) return 1.0 + (lumaAdjust[0] / 100.0);

    const double pos = clampVal(x, 0.0, 1.0) * static_cast<double>(n - 1);
    const size_t idx = std::min(static_cast<size_t>(std::floor(pos)), n - 2);
    const double t = pos - static_cast<double>(idx);

    const double m0 = 1.0 + (lumaAdjust[idx] / 100.0);
    const double m1 = 1.0 + (lumaAdjust[idx + 1] / 100.0);
    return m0 + (m1 - m0) * t;
}

// ---------------------------------------------------------------------------
// Plane processing (SIMD kernels + scalar tail)
// ---------------------------------------------------------------------------

// 8-bit LUT: scalar only (a general 256-entry byte table has no cheap vector
// primitive; see tweak_simd.h).
inline void applyLut8Plane(const uint8_t *srcBytes, ptrdiff_t srcStride,
                           uint8_t *dstBytes, ptrdiff_t dstStride, int width,
                           int height, const std::vector<uint8_t> &lut) noexcept {
    const uint8_t *table = lut.data();
    for (int y = 0; y < height; ++y) {
        TweakLut8RowScalar(srcBytes, table, dstBytes, width);
        srcBytes += srcStride;
        dstBytes += dstStride;
    }
}

inline void applyLut16Plane(const uint8_t *srcBytes, ptrdiff_t srcStride,
                            uint8_t *dstBytes, ptrdiff_t dstStride, int width,
                            int height, const std::vector<uint16_t> &lut,
                            const TweakKernels &k) noexcept {
    const uint16_t *table = lut.data();
    for (int y = 0; y < height; ++y) {
        const uint16_t *s = reinterpret_cast<const uint16_t *>(srcBytes);
        uint16_t *d = reinterpret_cast<uint16_t *>(dstBytes);
        int done = 0;
        if (k.lut16Row) done = k.lut16Row(s, table, d, width);
        TweakLut16RowScalar(s + done, table, d + done, width - done);
        srcBytes += srcStride;
        dstBytes += dstStride;
    }
}

inline void applyFloatAffinePlane(const uint8_t *srcBytes, ptrdiff_t srcStride,
                                  uint8_t *dstBytes, ptrdiff_t dstStride,
                                  int width, int height, float mul, float add,
                                  float lo, float hi,
                                  const TweakKernels &k) noexcept {
    for (int y = 0; y < height; ++y) {
        const float *s = reinterpret_cast<const float *>(srcBytes);
        float *d = reinterpret_cast<float *>(dstBytes);
        int done = 0;
        if (k.floatAffineRow)
            done = k.floatAffineRow(s, d, width, mul, add, lo, hi);
        TweakFloatAffineRowScalar(s + done, d + done, width - done, mul, add,
                                  lo, hi);
        srcBytes += srcStride;
        dstBytes += dstStride;
    }
}

// Per-sample piecewise curve; scalar only (the gain evaluation is inherently
// per-sample and must stay bit-identical to the reference).
inline void applyFloatCurvePlane(const uint8_t *srcBytes, ptrdiff_t srcStride,
                                 uint8_t *dstBytes, ptrdiff_t dstStride,
                                 int width, int height,
                                 const std::vector<double> &lumaAdjust,
                                 double cont, double bright) noexcept {
    for (int y = 0; y < height; ++y) {
        const float *s = reinterpret_cast<const float *>(srcBytes);
        float *d = reinterpret_cast<float *>(dstBytes);
        for (int x = 0; x < width; ++x) {
            const double val =
                static_cast<double>(s[x]) * evalLumaCurveMult(s[x], lumaAdjust);
            d[x] = static_cast<float>(clampVal(val * cont + bright, 0.0, 1.0));
        }
        srcBytes += srcStride;
        dstBytes += dstStride;
    }
}

// ---------------------------------------------------------------------------
// RAII helpers for VSNode / VSMap
// ---------------------------------------------------------------------------

struct VSNodeDeleter {
    const VSAPI *vsapi;
    void operator()(VSNode *n) const noexcept {
        if (n && vsapi) vsapi->freeNode(n);
    }
};
using VSNodePtr = std::unique_ptr<VSNode, VSNodeDeleter>;

struct VSMapDeleter {
    const VSAPI *vsapi;
    void operator()(VSMap *m) const noexcept {
        if (m && vsapi) vsapi->freeMap(m);
    }
};
using VSMapPtr = std::unique_ptr<VSMap, VSMapDeleter>;

// ---------------------------------------------------------------------------
// Tweak filter
// ---------------------------------------------------------------------------

struct TweakData {
    VSNode *node = nullptr;
    const VSVideoInfo *vi = nullptr; // borrowed; owned by node
    const VSAPI *vsapi = nullptr;
    const TweakKernels *k = nullptr;

    bool adjustLuma = false;
    bool hasLumaCurve = false;

    double bright = 0.0;
    double cont = 1.0;
    std::vector<double> lumaAdjust;

    std::vector<uint8_t> lut8;
    std::vector<uint16_t> lut16;

    ~TweakData() {
        if (node && vsapi) vsapi->freeNode(node);
    }
};

const VSFrame *VS_CC tweakGetFrame(int n, int activationReason,
                                   void *instanceData, void **,
                                   VSFrameContext *frameCtx, VSCore *core,
                                   const VSAPI *vsapi) {
    auto *d = static_cast<TweakData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) return nullptr;

    const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);
    if (!src) return nullptr;

    const VSVideoFormat *fi = &d->vi->format;
    VSFrame *dst =
        vsapi->newVideoFrame(fi, d->vi->width, d->vi->height, src, core);

    // Plane 0 (Luma / Y)
    {
        const int w = vsapi->getFrameWidth(src, 0);
        const int h = vsapi->getFrameHeight(src, 0);
        const ptrdiff_t srcStride = vsapi->getStride(src, 0);
        const ptrdiff_t dstStride = vsapi->getStride(dst, 0);
        const uint8_t *sptr = vsapi->getReadPtr(src, 0);
        uint8_t *dptr = vsapi->getWritePtr(dst, 0);

        if (!d->adjustLuma) {
            vsh::bitblt(dptr, dstStride, sptr, srcStride,
                        static_cast<size_t>(w) * fi->bytesPerSample, h);
        } else if (fi->sampleType == stInteger && fi->bytesPerSample == 1) {
            applyLut8Plane(sptr, srcStride, dptr, dstStride, w, h, d->lut8);
        } else if (fi->sampleType == stInteger && fi->bytesPerSample == 2) {
            applyLut16Plane(sptr, srcStride, dptr, dstStride, w, h, d->lut16,
                            *d->k);
        } else if (fi->sampleType == stFloat && fi->bytesPerSample == 4) {
            if (d->hasLumaCurve) {
                applyFloatCurvePlane(sptr, srcStride, dptr, dstStride, w, h,
                                     d->lumaAdjust, d->cont, d->bright);
            } else {
                applyFloatAffinePlane(sptr, srcStride, dptr, dstStride, w, h,
                                      static_cast<float>(d->cont),
                                      static_cast<float>(d->bright), 0.0f,
                                      1.0f, *d->k);
            }
        }
    }

    // Remaining planes (U, V, ...) copied with per-plane stride
    for (int p = 1; p < fi->numPlanes; ++p) {
        vsh::bitblt(vsapi->getWritePtr(dst, p), vsapi->getStride(dst, p),
                    vsapi->getReadPtr(src, p), vsapi->getStride(src, p),
                    static_cast<size_t>(vsapi->getFrameWidth(src, p)) *
                        fi->bytesPerSample,
                    vsapi->getFrameHeight(src, p));
    }

    vsapi->freeFrame(src);
    return dst;
}

void VS_CC tweakFree(void *instanceData, VSCore *, const VSAPI *) {
    delete static_cast<TweakData *>(instanceData);
}

// Hue/saturation rotation via the built-in std plugin (ShufflePlanes + Expr),
// mirroring adjust.py. Consumes nothing: `node` stays owned by the caller.
VSNodePtr tweakChroma(VSNodePtr node, double multCos, double multSin,
                      const VSVideoFormat *fi, bool coring, VSCore *core,
                      VSMap *out, const VSAPI *vsapi) {
    VSPlugin *std = vsapi->getPluginByID("com.vapoursynth.std", core);
    if (!std) {
        vsapi->mapSetError(out, "Tweak: standard plugin (com.vapoursynth.std) not found");
        return {nullptr, {vsapi}};
    }

    VSMapPtr args(vsapi->createMap(), {vsapi});
    vsapi->mapSetNode(args.get(), "clips", node.get(), maReplace);
    vsapi->mapSetInt(args.get(), "planes", 1, maReplace);
    vsapi->mapSetInt(args.get(), "colorfamily", cfGray, maReplace);

    VSMapPtr uPlaneMap(vsapi->invoke(std, "ShufflePlanes", args.get()), {vsapi});
    if (const char *err = vsapi->mapGetError(uPlaneMap.get())) {
        vsapi->mapSetError(out, err);
        return {nullptr, {vsapi}};
    }
    VSNodePtr usrc(vsapi->mapGetNode(uPlaneMap.get(), "clip", 0, nullptr), {vsapi});

    vsapi->mapSetInt(args.get(), "planes", 2, maReplace);
    VSMapPtr vPlaneMap(vsapi->invoke(std, "ShufflePlanes", args.get()), {vsapi});
    if (const char *err = vsapi->mapGetError(vPlaneMap.get())) {
        vsapi->mapSetError(out, err);
        return {nullptr, {vsapi}};
    }
    VSNodePtr vsrc(vsapi->mapGetNode(vPlaneMap.get(), "clip", 0, nullptr), {vsapi});

    char exprU[256];
    char exprV[256];
    if (fi->sampleType == stFloat) {
        std::snprintf(exprU, sizeof(exprU), "x %.15g * y %.15g * + -0.5 max 0.5 min",
                      multCos, multSin);
        std::snprintf(exprV, sizeof(exprV), "y %.15g * x %.15g * - -0.5 max 0.5 min",
                      multCos, multSin);
    } else {
        const int bits = fi->bitsPerSample;
        const int shift = bits - 8;
        const int gray = 128 << shift;
        const int cMin = coring ? (16 << shift) : 0;
        const int cMax = coring ? (240 << shift) : ((1 << bits) - 1);

        std::snprintf(exprU, sizeof(exprU),
                      "x %d - %.15g * y %d - %.15g * + %d + %d max %d min",
                      gray, multCos, gray, multSin, gray, cMin, cMax);
        std::snprintf(exprV, sizeof(exprV),
                      "y %d - %.15g * x %d - %.15g * - %d + %d max %d min",
                      gray, multCos, gray, multSin, gray, cMin, cMax);
    }

    vsapi->clearMap(args.get());
    vsapi->mapSetNode(args.get(), "clips", usrc.get(), maReplace);
    vsapi->mapSetNode(args.get(), "clips", vsrc.get(), maAppend);
    vsapi->mapSetData(args.get(), "expr", exprU, -1, dtUtf8, maReplace);

    VSMapPtr uOutMap(vsapi->invoke(std, "Expr", args.get()), {vsapi});
    if (const char *err = vsapi->mapGetError(uOutMap.get())) {
        vsapi->mapSetError(out, err);
        return {nullptr, {vsapi}};
    }
    VSNodePtr udst(vsapi->mapGetNode(uOutMap.get(), "clip", 0, nullptr), {vsapi});

    vsapi->mapSetData(args.get(), "expr", exprV, -1, dtUtf8, maReplace);
    VSMapPtr vOutMap(vsapi->invoke(std, "Expr", args.get()), {vsapi});
    if (const char *err = vsapi->mapGetError(vOutMap.get())) {
        vsapi->mapSetError(out, err);
        return {nullptr, {vsapi}};
    }
    VSNodePtr vdst(vsapi->mapGetNode(vOutMap.get(), "clip", 0, nullptr), {vsapi});

    vsapi->clearMap(args.get());
    vsapi->mapSetNode(args.get(), "clips", node.get(), maReplace);
    vsapi->mapSetNode(args.get(), "clips", udst.get(), maAppend);
    vsapi->mapSetNode(args.get(), "clips", vdst.get(), maAppend);
    const int64_t planes[3] = {0, 0, 0};
    vsapi->mapSetIntArray(args.get(), "planes", planes, 3);
    vsapi->mapSetInt(args.get(), "colorfamily", fi->colorFamily, maReplace);

    VSMapPtr tweakedMap(vsapi->invoke(std, "ShufflePlanes", args.get()), {vsapi});
    if (const char *err = vsapi->mapGetError(tweakedMap.get())) {
        vsapi->mapSetError(out, err);
        return {nullptr, {vsapi}};
    }
    return VSNodePtr(vsapi->mapGetNode(tweakedMap.get(), "clip", 0, nullptr), {vsapi});
}

void VS_CC tweakCreate(const VSMap *in, VSMap *out, void *, VSCore *core,
                       const VSAPI *vsapi) {
    int err = 0;
    VSNodePtr node(vsapi->mapGetNode(in, "clip", 0, &err), {vsapi});
    if (err || !node) {
        vsapi->mapSetError(out, "Tweak: clip is required");
        return;
    }
    const VSVideoInfo *vi = vsapi->getVideoInfo(node.get());

    if (!vsh::isConstantVideoFormat(vi)) {
        vsapi->mapSetError(out, "Tweak: only clips with constant format are accepted");
        return;
    }
    const VSVideoFormat *fi = &vi->format;
    if (fi->colorFamily == cfRGB) {
        vsapi->mapSetError(out, "Tweak: RGB clips are not accepted");
        return;
    }
    const bool isInt8 = (fi->sampleType == stInteger && fi->bytesPerSample == 1);
    const bool isInt16 = (fi->sampleType == stInteger && fi->bytesPerSample == 2 &&
                          fi->bitsPerSample >= 9 && fi->bitsPerSample <= 16);
    const bool isFloat32 = (fi->sampleType == stFloat && fi->bytesPerSample == 4);
    if (!isInt8 && !isInt16 && !isFloat32) {
        vsapi->mapSetError(
            out, "Tweak: only 8-16 bit integer and 32-bit float formats are supported");
        return;
    }

    double hue = vsapi->mapGetFloat(in, "hue", 0, &err);
    if (err) hue = 0.0;

    double sat = vsapi->mapGetFloat(in, "sat", 0, &err);
    if (err) sat = 1.0;

    double bright = vsapi->mapGetFloat(in, "bright", 0, &err);
    const bool hasBright = (err == 0);
    if (err) bright = 0.0;

    double cont = vsapi->mapGetFloat(in, "cont", 0, &err);
    const bool hasCont = (err == 0);
    if (err) cont = 1.0;

    const int64_t coringInt = vsapi->mapGetInt(in, "coring", 0, &err);
    const bool coring = (err != 0) ? true : (coringInt != 0);

    std::vector<double> lumaAdjust;
    const int numLuma = vsapi->mapNumElements(in, "luma");
    if (numLuma > 0) {
        const double *arr = vsapi->mapGetFloatArray(in, "luma", &err);
        if (!err && arr) lumaAdjust.assign(arr, arr + numLuma);
    }

    // Apply chroma rotation via std.Expr when requested on non-Gray clips
    if ((hue != 0.0 || sat != 1.0) && fi->colorFamily != cfGray &&
        fi->numPlanes >= 3) {
        const double rad = toRadians(hue);
        node = tweakChroma(std::move(node), std::cos(rad) * sat,
                           std::sin(rad) * sat, fi, coring, core, out, vsapi);
        if (!node) return;
        vi = vsapi->getVideoInfo(node.get());
        fi = &vi->format;
    }

    auto data = std::make_unique<TweakData>();
    data->vi = vi;
    data->vsapi = vsapi;
    data->k = TweakSelectKernels();
    data->bright = bright;
    data->cont = cont;
    data->lumaAdjust = std::move(lumaAdjust);
    data->hasLumaCurve = !data->lumaAdjust.empty();
    data->adjustLuma = hasBright || hasCont || data->hasLumaCurve;

    if (data->adjustLuma && fi->sampleType == stInteger) {
        const int bits = fi->bitsPerSample;
        const int shift = bits - 8;
        const int maxSample = (1 << bits) - 1;
        const int lumaMin = coring ? (16 << shift) : 0;
        const int lumaMax = coring ? (235 << shift) : maxSample;

        // If only the legacy `luma` curve is passed without bright/cont,
        // respect [0, maxSample]; with bright/cont/coring active, clamp to
        // the coring range like adjust.py.
        const int clampLo = (hasBright || hasCont) ? lumaMin : 0;
        const int clampHi = (hasBright || hasCont) ? lumaMax : maxSample;

        if (isInt8) {
            data->lut8.resize(256);
            for (int i = 0; i <= maxSample; ++i) {
                double val = static_cast<double>(i);
                if (data->hasLumaCurve) {
                    val *= evalLumaCurveMult(val / static_cast<double>(maxSample),
                                             data->lumaAdjust);
                }
                if (hasBright || hasCont) {
                    val = (val - lumaMin) * cont + bright + lumaMin;
                }
                data->lut8[i] = static_cast<uint8_t>(roundAndClampInt(val, clampLo, clampHi));
            }
        } else {
            // Two spare entries: the AVX2 gather reads the 4-byte word holding
            // entries [i, i+1] of this 16-bit table.
            data->lut16.resize(static_cast<size_t>(maxSample) + 2);
            for (int i = 0; i <= maxSample; ++i) {
                double val = static_cast<double>(i);
                if (data->hasLumaCurve) {
                    val *= evalLumaCurveMult(val / static_cast<double>(maxSample),
                                             data->lumaAdjust);
                }
                if (hasBright || hasCont) {
                    val = (val - lumaMin) * cont + bright + lumaMin;
                }
                data->lut16[i] =
                    static_cast<uint16_t>(roundAndClampInt(val, clampLo, clampHi));
            }
        }
    }

    data->node = node.release();
    // Release into a named raw pointer first: mixing data.release() with
    // data->vi in one call expression is an unspecified-order use-after-null.
    TweakData *raw = data.release();
    VSFilterDependency deps[] = {{raw->node, rpStrictSpatial}};
    vsapi->createVideoFilter(out, "Tweak", raw->vi, tweakGetFrame, tweakFree,
                             fmParallel, deps, 1, raw, core);
}

// ---------------------------------------------------------------------------
// RGB filter
// ---------------------------------------------------------------------------

struct RgbData {
    VSNode *node = nullptr;
    VSVideoInfo vi;
    const VSAPI *vsapi = nullptr;
    const TweakKernels *k = nullptr;

    double gain[3] = {1.0, 1.0, 1.0};
    std::vector<uint8_t> lut8[3];
    std::vector<uint16_t> lut16[3];

    ~RgbData() {
        if (node && vsapi) vsapi->freeNode(node);
    }
};

const VSFrame *VS_CC rgbGetFrame(int n, int activationReason, void *instanceData,
                                 void **, VSFrameContext *frameCtx,
                                 VSCore *core, const VSAPI *vsapi) {
    auto *d = static_cast<RgbData *>(instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady) return nullptr;

    const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);
    if (!src) return nullptr;

    const VSVideoFormat *fi = &d->vi.format;
    VSFrame *dst =
        vsapi->newVideoFrame(fi, d->vi.width, d->vi.height, src, core);

    for (int p = 0; p < fi->numPlanes; ++p) {
        const int w = vsapi->getFrameWidth(src, p);
        const int h = vsapi->getFrameHeight(src, p);
        const ptrdiff_t srcStride = vsapi->getStride(src, p);
        const ptrdiff_t dstStride = vsapi->getStride(dst, p);
        const uint8_t *sptr = vsapi->getReadPtr(src, p);
        uint8_t *dptr = vsapi->getWritePtr(dst, p);

        if (p >= 3 || d->gain[p] == 1.0) {
            vsh::bitblt(dptr, dstStride, sptr, srcStride,
                        static_cast<size_t>(w) * fi->bytesPerSample, h);
        } else if (fi->sampleType == stInteger && fi->bytesPerSample == 1) {
            applyLut8Plane(sptr, srcStride, dptr, dstStride, w, h, d->lut8[p]);
        } else if (fi->sampleType == stInteger && fi->bytesPerSample == 2) {
            applyLut16Plane(sptr, srcStride, dptr, dstStride, w, h, d->lut16[p],
                            *d->k);
        } else if (fi->sampleType == stFloat && fi->bytesPerSample == 4) {
            applyFloatAffinePlane(sptr, srcStride, dptr, dstStride, w, h,
                                  static_cast<float>(d->gain[p]), 0.0f, 0.0f,
                                  1.0f, *d->k);
        }
    }

    vsapi->freeFrame(src);
    return dst;
}

void VS_CC rgbFree(void *instanceData, VSCore *, const VSAPI *) {
    delete static_cast<RgbData *>(instanceData);
}

void VS_CC rgbCreate(const VSMap *in, VSMap *out, void *, VSCore *core,
                     const VSAPI *vsapi) {
    int err = 0;
    VSNodePtr node(vsapi->mapGetNode(in, "clip", 0, &err), {vsapi});
    if (err || !node) {
        vsapi->mapSetError(out, "RGB: clip is required");
        return;
    }
    const VSVideoInfo *vi = vsapi->getVideoInfo(node.get());

    if (!vsh::isConstantVideoFormat(vi)) {
        vsapi->mapSetError(out, "RGB: only clips with constant format are accepted");
        return;
    }

    if (vi->format.colorFamily != cfRGB) {
        VSPlugin *resize = vsapi->getPluginByID("com.vapoursynth.resize", core);
        if (!resize) {
            vsapi->mapSetError(out, "RGB: resize plugin (com.vapoursynth.resize) not found");
            return;
        }
        VSMapPtr args(vsapi->createMap(), {vsapi});
        vsapi->mapSetNode(args.get(), "clip", node.get(), maReplace);
        vsapi->mapSetInt(args.get(), "format", pfRGB24, maReplace);

        VSMapPtr image(vsapi->invoke(resize, "Spline36", args.get()), {vsapi});
        if (const char *e = vsapi->mapGetError(image.get())) {
            vsapi->mapSetError(out, e);
            return;
        }
        node.reset(vsapi->mapGetNode(image.get(), "clip", 0, nullptr));
        vi = vsapi->getVideoInfo(node.get());
    }

    const VSVideoFormat *fi = &vi->format;
    const bool isInt8 = (fi->sampleType == stInteger && fi->bytesPerSample == 1);
    const bool isInt16 = (fi->sampleType == stInteger && fi->bytesPerSample == 2 &&
                          fi->bitsPerSample >= 9 && fi->bitsPerSample <= 16);
    const bool isFloat32 = (fi->sampleType == stFloat && fi->bytesPerSample == 4);
    if (!isInt8 && !isInt16 && !isFloat32) {
        vsapi->mapSetError(
            out, "RGB: only 8-16 bit integer and 32-bit float RGB formats are supported");
        return;
    }

    double red = vsapi->mapGetFloat(in, "red", 0, &err);
    if (err) red = 1.0;
    double green = vsapi->mapGetFloat(in, "green", 0, &err);
    if (err) green = 1.0;
    double blue = vsapi->mapGetFloat(in, "blue", 0, &err);
    if (err) blue = 1.0;

    auto data = std::make_unique<RgbData>();
    data->vi = *vi;
    data->vsapi = vsapi;
    data->k = TweakSelectKernels();
    data->gain[0] = red;
    data->gain[1] = green;
    data->gain[2] = blue;

    if (fi->sampleType == stInteger) {
        const int maxSample = (1 << fi->bitsPerSample) - 1;
        for (int p = 0; p < 3; ++p) {
            if (isInt8) {
                data->lut8[p].resize(256);
                for (int i = 0; i <= maxSample; ++i) {
                    data->lut8[p][i] = static_cast<uint8_t>(
                        roundAndClampInt(i * data->gain[p], 0, maxSample));
                }
            } else {
                data->lut16[p].resize(static_cast<size_t>(maxSample) + 2);
                for (int i = 0; i <= maxSample; ++i) {
                    data->lut16[p][i] = static_cast<uint16_t>(
                        roundAndClampInt(i * data->gain[p], 0, maxSample));
                }
            }
        }
    }

    data->node = node.release();
    RgbData *raw = data.release();
    VSFilterDependency deps[] = {{raw->node, rpStrictSpatial}};
    vsapi->createVideoFilter(out, "RGB", &raw->vi, rgbGetFrame, rgbFree,
                             fmParallel, deps, 1, raw, core);
}

} // namespace

// ---------------------------------------------------------------------------
// Plugin entry point (API 4)
// ---------------------------------------------------------------------------

VS_EXTERNAL_API(void)
VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    vspapi->configPlugin("xyz.noctem.tweak", "tweak",
                         "Filter for luma and chroma adjustment",
                         VS_MAKE_VERSION(0, 2), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction(
        "Tweak",
        "clip:vnode;sat:float:opt;hue:float:opt;bright:float:opt;"
        "cont:float:opt;coring:int:opt;luma:float[]:opt;",
        "clip:vnode;", tweakCreate, nullptr, plugin);
    vspapi->registerFunction(
        "RGB", "clip:vnode;red:float:opt;green:float:opt;blue:float:opt;",
        "clip:vnode;", rgbCreate, nullptr, plugin);
}

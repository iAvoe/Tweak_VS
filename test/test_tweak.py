"""End-to-end test for the tweak plugin against the installed VapourSynth.

Usage: python test/test_tweak.py [path/to/tweak.dll]

Builds a deterministic ramp clip in memory (no external source filter is
needed: lsmas is not part of the VapourSynth PyPI package), applies Tweak/RGB
and compares the output planes against an independent Python reference
(adjust.py / tweak.cpp semantics). Exact match expected for the LUT and float
affine paths; +/-1 tolerance for the std.Expr chroma rotation (rounding
differences).
"""

import ctypes
import math
import os
import sys

import numpy as np
import vapoursynth as vs

core = vs.core

PLUGIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "tweak.dll")

failures = 0


def check(name, ok, detail=""):
    global failures
    status = "PASS" if ok else "FAIL"
    print(f"{status}: {name} {detail}")
    if not ok:
        failures += 1


def read_plane(frame, plane, dtype, w, h):
    stride = frame.get_stride(plane)
    ptr = frame.get_read_ptr(plane)
    addr = ptr.value if hasattr(ptr, "value") else int(ptr)
    buf = np.ctypeslib.as_array((ctypes.c_uint8 * (stride * h)).from_address(addr))
    rows = buf.reshape(h, stride)[:, : w * dtype().itemsize]
    # np.array always copies. ascontiguousarray would alias the frame's own
    # memory when the slice is already contiguous (stride == used width), and
    # the frame pool can recycle that buffer once later filters run.
    return np.array(rows).view(dtype)


def get_plane(clip, plane, dtype, w, h):
    return read_plane(clip.get_frame(0), plane, dtype, w, h)


# ---------------------------------------------------------------------------
# Reference implementations (mirror tweak.cpp / adjust.py)
# ---------------------------------------------------------------------------

def eval_curve(x, adj):
    """Piecewise-linear luma multiplier; works for scalar or array x."""
    n = len(adj)
    if n == 0:
        return 1.0
    if n == 1:
        return 1.0 + adj[0] / 100.0
    x = np.asarray(x, dtype=float)
    pos = np.clip(x, 0.0, 1.0) * (n - 1)
    idx = np.minimum(np.floor(pos).astype(int), n - 2)
    t = pos - idx
    a = np.asarray(adj, dtype=float)
    m0 = 1.0 + a[idx] / 100.0
    m1 = 1.0 + a[idx + 1] / 100.0
    return m0 + (m1 - m0) * t


def round_half(val):
    return int(math.floor(val + 0.5))


def clamp(v, lo, hi):
    return np.clip(v, lo, hi)


def build_lut(bits, bright, cont, coring, luma=None, apply_bc=True):
    """Returns the luma LUT for sample values 0..(2^bits - 1)."""
    shift = bits - 8
    max_sample = (1 << bits) - 1
    luma_min = (16 << shift) if coring else 0
    luma_max = (235 << shift) if coring else max_sample
    clamp_lo = luma_min if apply_bc else 0
    clamp_hi = luma_max if apply_bc else max_sample
    lut = []
    for i in range(max_sample + 1):
        val = float(i)
        if luma:
            val *= eval_curve(i / max_sample, luma)
        if apply_bc:
            val = (val - luma_min) * cont + bright + luma_min
        lut.append(int(clamp(round_half(val), clamp_lo, clamp_hi)))
    return lut


def write_plane(frame, plane, rows, stride):
    """Fill a plane from per-row byte values (mirror of read_plane)."""
    ptr = frame.get_write_ptr(plane)
    addr = ptr.value if hasattr(ptr, "value") else int(ptr)
    buf = (ctypes.c_uint8 * (stride * len(rows))).from_address(addr)
    for y, row in enumerate(rows):
        for x, val in enumerate(row):
            buf[y * stride + x] = val


def make_ramp_clip(w=64, h=64):
    """Deterministic YUV420P8 ramp built in memory: the CI test environment
    only has the VapourSynth wheel, which ships no source filter (lsmas)."""
    clip = core.std.BlankClip(width=w, height=h, format=vs.YUV420P8, length=1)
    y = [[(x + row * w) % 256 for x in range(w)] for row in range(h)]
    u = [[(x * 7 + 3) % 256 for x in range(w // 2)] for _ in range(h // 2)]
    v = [[(x * 3 + 11) % 256 for x in range(w // 2)] for _ in range(h // 2)]

    def fill(n, f):
        # BlankClip frames are read-only; copy() gives a writable frame.
        out = f.copy()
        for plane, rows in enumerate((y, u, v)):
            write_plane(out, plane, rows, out.get_stride(plane))
        return out

    return core.std.ModifyFrame(clip, clip, fill)


def main():
    # With no argument the plugin may already be autoloaded from
    # site-packages/vapoursynth/plugins (wheel install, as used in CI).
    if not hasattr(core, "tweak"):
        core.std.LoadPlugin(PLUGIN)
    plugin = core.tweak
    check("plugin loads", hasattr(plugin, "Tweak") and hasattr(plugin, "RGB"))

    clip8 = make_ramp_clip()
    check("source format", clip8.format.id == vs.YUV420P8,
          f"(got {clip8.format.name if clip8.format else None})")

    w, h = clip8.width, clip8.height
    y8 = get_plane(clip8, 0, np.uint8, w, h)
    u8 = get_plane(clip8, 1, np.uint8, w // 2, h // 2)
    v8 = get_plane(clip8, 2, np.uint8, w // 2, h // 2)

    # --- identity -------------------------------------------------------
    ident = plugin.Tweak(clip8)
    ok = np.array_equal(get_plane(ident, 0, np.uint8, w, h), y8)
    check("Tweak() identity (8-bit)", ok)

    # --- bright/cont, coring on/off (8-bit LUT path) ---------------------
    for bright, cont, coring in [(10.0, 1.5, True), (-5.0, 0.8, False),
                                 (0.0, 2.0, True), (127.0, 1.0, True)]:
        out = plugin.Tweak(clip8, bright=bright, cont=cont, coring=1 if coring else 0)
        lut = build_lut(8, bright, cont, coring)
        lut_arr = np.array(lut, dtype=np.uint8)
        ref = lut_arr[y8]
        got = get_plane(out, 0, np.uint8, w, h)
        check(f"Tweak bright={bright} cont={cont} coring={coring} (8-bit)",
              np.array_equal(ref, got))
        # chroma untouched
        check(f"  chroma untouched (bright={bright})",
              np.array_equal(get_plane(out, 1, np.uint8, w // 2, h // 2), u8)
              and np.array_equal(get_plane(out, 2, np.uint8, w // 2, h // 2), v8))

    # --- legacy luma curve (8-bit) ---------------------------------------
    luma = [20.0, -10.0, 5.0]
    out = plugin.Tweak(clip8, luma=luma)
    lut = build_lut(8, 0.0, 1.0, True, luma=luma, apply_bc=False)
    ref = np.array(lut, dtype=np.uint8)[y8]
    check("Tweak luma curve (8-bit)",
          np.array_equal(ref, get_plane(out, 0, np.uint8, w, h)))

    # --- hue/sat rotation (chroma Expr path) ------------------------------
    hue, sat = 90.0, 1.5
    rad = math.radians(hue)
    mc, ms = math.cos(rad) * sat, math.sin(rad) * sat
    gray = 128
    out = plugin.Tweak(clip8, hue=hue, sat=sat)
    for plane, src, sign in ((1, u8, +1), (2, v8, -1)):
        other = v8 if plane == 1 else u8
        val = (src.astype(float) - gray) * mc + sign * (other.astype(float) - gray) * ms + gray
        ref = np.clip(val, 16, 240).astype(np.uint8)
        got = get_plane(out, plane, np.uint8, w // 2, h // 2)
        diff = np.abs(ref.astype(int) - got.astype(int))
        check(f"Tweak hue/sat plane {plane}", diff.max(initial=0) <= 1,
              f"(max diff {diff.max() if diff.size else 0})")
    check("Tweak hue/sat luma untouched",
          np.array_equal(get_plane(out, 0, np.uint8, w, h), y8))

    # --- 16-bit LUT path (YUV420P10 via resize) ---------------------------
    clip10 = core.resize.Point(clip8, format=vs.YUV420P10, dither_type="none")
    y10 = get_plane(clip10, 0, np.uint16, w, h)
    bright, cont = 20.0, 1.25
    out = plugin.Tweak(clip10, bright=bright, cont=cont)
    lut = build_lut(10, bright, cont, True)
    ref = np.array(lut, dtype=np.uint16)[y10]
    check("Tweak bright/cont (10-bit LUT + AVX2 gather)",
          np.array_equal(ref, get_plane(out, 0, np.uint16, w, h)))

    # --- float affine path (YUV420PS via resize) ---------------------------
    clipf = core.resize.Point(clip8, format=vs.YUV420PS, dither_type="none")
    yf = get_plane(clipf, 0, np.float32, w, h)
    bright, cont = 0.1, 1.5
    out = plugin.Tweak(clipf, bright=bright, cont=cont)
    fm = np.float32(cont)
    fa = np.float32(bright)
    ref = np.clip(yf * fm + fa, 0.0, 1.0).astype(np.float32)
    got = get_plane(out, 0, np.float32, w, h)
    check("Tweak bright/cont (float affine)", np.array_equal(ref, got))

    # --- float luma curve (scalar path, double math) -----------------------
    luma = [30.0, -20.0]
    out = plugin.Tweak(clipf, luma=luma)
    ref = np.clip(yf.astype(float) * eval_curve(yf, luma), 0.0, 1.0).astype(np.float32)
    check("Tweak luma curve (float)", np.array_equal(ref, get_plane(out, 0, np.float32, w, h)))

    # --- RGB filter: per-channel gain LUT ---------------------------------
    # Feed RGB directly (the YUV->RGB auto-conversion needs source color
    # metadata that a synthetic clip lacks). Distinct per-plane colors with
    # distinct gains exercise per-plane gain routing; the LUT math itself is
    # covered exhaustively by the YUV 8/10-bit tests above (same
    # roundAndClampInt), so a few well-chosen points suffice here.
    gains = (1.3, 0.7, 1.0)
    rgb_in = core.std.BlankClip(width=w, height=h, format=vs.RGB24,
                                color=(40, 80, 120))
    out = plugin.RGB(rgb_in, red=gains[0], green=gains[1], blue=gains[2])
    ok = True
    for p, gain in enumerate(gains):
        lut = np.array([int(clamp(round_half(i * gain), 0, 255))
                        for i in range(256)], dtype=np.uint8)
        ref = lut[get_plane(rgb_in, p, np.uint8, w, h)]
        ok = ok and np.array_equal(ref, get_plane(out, p, np.uint8, w, h))
    check("RGB gains (RGB24 direct, per-plane LUT)", ok)

    # --- RGB native 16-bit (RGB48) -----------------------------------------
    rgb48 = core.std.BlankClip(width=w, height=h, format=vs.RGB48,
                               color=(1000, 2000, 3000))
    out = plugin.RGB(rgb48, red=1.1, green=1.1, blue=1.1)
    ok = True
    for p in range(3):
        lut = np.array([int(clamp(round_half(i * 1.1), 0, 65535))
                        for i in range(65536)], dtype=np.uint16)
        ref = lut[get_plane(rgb48, p, np.uint16, w, h)]
        ok = ok and np.array_equal(ref, get_plane(out, p, np.uint16, w, h))
    check("RGB gains (native RGB48, 16-bit LUT)", ok)

    print("FAILURES:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
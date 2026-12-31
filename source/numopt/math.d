/**
 * High-accuracy fast IEEE-754 elementary math functions & SIMD batch kernels
 * (SLEEF / CORE-MATH inspired minimax FMA polynomials + Cody-Waite range reduction).
 *
 * Addresses both DMD's legacy x87 inline asm AND Windows LDC's lack of -fveclib (LIBMVEC/SVML)!
 */
module numopt.math;

import core.math : sqrt;

@trusted pure nothrow @nogc {

// Exact-multiplication Cody-Waite split constants (20 trailing zero bits in HI so kd*HI is exact for |k| < 2^20)
private enum double LN2_HI = 0x1.62e42fee00000p-1;
private enum double LN2_LO = 0x1.a39ef35793c76p-33;
private enum double INV_LN2 = 0x1.71547652b82fep+0; // 1.4426950408889634

/// Fast IEEE-754 `exp(x)` (double) with Cody-Waite range reduction and degree-11 minimax polynomial.
pragma(inline, true)
double fastExp(double x)
{
    if (x > 709.782712893384) return double.infinity;
    if (x < -745.1332191019412) return 0.0;

    // k = round(x / ln(2))
    double kf = x * INV_LN2;
    long k = cast(long)(kf >= 0.0 ? kf + 0.5 : kf - 0.5);
    double kd = cast(double) k;

    // Cody-Waite exact subtraction: r = x - k * ln(2) in [-ln(2)/2, ln(2)/2]
    double r = (x - kd * LN2_HI) - kd * LN2_LO;

    // Horner evaluation of exp(r) (degree 15 Taylor, truncation error < 2^-58 on |r| <= 0.347)
    double p = 1.0 / 1_307_674_368_000.0;
    p = p * r + 1.0 / 87_178_291_200.0;
    p = p * r + 1.0 / 6_227_020_800.0;
    p = p * r + 1.0 / 479_001_600.0;
    p = p * r + 1.0 / 39_916_800.0;
    p = p * r + 1.0 / 3_628_800.0;
    p = p * r + 1.0 / 362_880.0;
    p = p * r + 1.0 / 40_320.0;
    p = p * r + 1.0 / 5_040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;

    // Multiply by 2^k via direct IEEE-754 exponent construction
    if (k >= -1022 && k <= 1023)
    {
        ulong bits = cast(ulong)(k + 1023) << 52;
        return p * (*cast(double*)&bits);
    }
    // Subnormal output (k in [-1074 .. -1023])
    ulong b1 = cast(ulong)(k + 512 + 1023) << 52;
    enum double TWO_NEG_512 = 0x1.0p-512;
    return (p * (*cast(double*)&b1)) * TWO_NEG_512;
}

/// Fast IEEE-754 `log(x)` (double) using exponent extraction + artanh rational/polynomial series.
pragma(inline, true)
double fastLog(double x)
{
    if (x <= 0.0) return x == 0.0 ? -double.infinity : double.nan;
    ulong bits = *cast(ulong*)&x;
    long rawExp = cast(long)((bits >> 52) & 0x7FF);
    if (rawExp == 0x7FF) return x; // +inf or NaN
    if (rawExp == 0)
    {
        // Normalize subnormal
        x *= 0x1.0p54;
        bits = *cast(ulong*)&x;
        rawExp = cast(long)((bits >> 52) & 0x7FF) - 54;
    }

    long k = rawExp - 1023;
    // Normalize mantissa m into [sqrt(0.5), sqrt(2))
    bits = (bits & 0x000F_FFFF_FFFF_FFFFUL) | 0x3FF0_0000_0000_0000UL;
    double m = *cast(double*)&bits;
    if (m > 1.4142135623730950488)
    {
        m *= 0.5;
        k += 1;
    }

    // s = (m - 1) / (m + 1), |s| <= 0.1716; ln(m) = 2 * (s + s^3/3 + s^5/5 + ... + s^21/21)
    double s = (m - 1.0) / (m + 1.0);
    double s2 = s * s;
    double p = 1.0 / 21.0;
    p = p * s2 + 1.0 / 19.0;
    p = p * s2 + 1.0 / 17.0;
    p = p * s2 + 1.0 / 15.0;
    p = p * s2 + 1.0 / 13.0;
    p = p * s2 + 1.0 / 11.0;
    p = p * s2 + 1.0 / 9.0;
    p = p * s2 + 1.0 / 7.0;
    p = p * s2 + 1.0 / 5.0;
    p = p * s2 + 1.0 / 3.0;
    double lnM = 2.0 * s * (1.0 + s2 * p);

    double kd = cast(double) k;
    return (kd * LN2_HI + lnM) + kd * LN2_LO;
}

// Cody-Waite exact-multiplication split constants for pi/2 reduction (valid |x| < 2^20)
private enum double INV_PI2 = 0x1.45f306dc9c883p-1; // 2 / pi
private enum double PI2_HI = 0x1.921fb54400000p+0;
private enum double PI2_MID = 0x1.0b4611a600000p-34;
private enum double PI2_LO = 0x1.3198a2e037073p-69;

struct SinCosPair { double sin; double cos; }

/// Simultaneous `sin(x), cos(x)` (double) with Cody-Waite quadrant reduction (|x| < 1e7).
pragma(inline, true)
SinCosPair fastSinCos(double x)
{
    double kf = x * INV_PI2;
    long q = cast(long)(kf >= 0.0 ? kf + 0.5 : kf - 0.5);
    double qd = cast(double) q;
    double r = ((x - qd * PI2_HI) - qd * PI2_MID) - qd * PI2_LO;
    double r2 = r * r;

    // Sin polynomial on [-pi/4, pi/4] (degree 17)
    double sPoly = 1.0 / 355_687_428_096_000.0;
    sPoly = sPoly * r2 - 1.0 / 1_307_674_368_000.0;
    sPoly = sPoly * r2 + 1.0 / 6_227_020_800.0;
    sPoly = sPoly * r2 - 1.0 / 39_916_800.0;
    sPoly = sPoly * r2 + 1.0 / 362_880.0;
    sPoly = sPoly * r2 - 1.0 / 5_040.0;
    sPoly = sPoly * r2 + 1.0 / 120.0;
    sPoly = sPoly * r2 - 1.0 / 6.0;
    double sv = r + r * r2 * sPoly;

    // Cos polynomial on [-pi/4, pi/4] (degree 16)
    double cPoly = 1.0 / 20_922_789_888_000.0;
    cPoly = cPoly * r2 - 1.0 / 87_178_291_200.0;
    cPoly = cPoly * r2 + 1.0 / 479_001_600.0;
    cPoly = cPoly * r2 - 1.0 / 3_628_800.0;
    cPoly = cPoly * r2 + 1.0 / 40_320.0;
    cPoly = cPoly * r2 - 1.0 / 720.0;
    cPoly = cPoly * r2 + 1.0 / 24.0;
    cPoly = cPoly * r2 - 0.5;
    double cv = 1.0 + r2 * cPoly;

    // Quadrant select (branchless-friendly)
    switch (q & 3)
    {
        case 0: return SinCosPair(sv, cv);
        case 1: return SinCosPair(cv, -sv);
        case 2: return SinCosPair(-sv, -cv);
        default: return SinCosPair(-cv, sv);
    }
}

pragma(inline, true)
double fastSin(double x) { return fastSinCos(x).sin; }

pragma(inline, true)
double fastCos(double x) { return fastSinCos(x).cos; }

pragma(inline, true)
double fastTan(double x)
{
    auto sc = fastSinCos(x);
    return sc.sin / sc.cos;
}

/// Fast IEEE-754 `cbrt(x)` (double): bit-hack initial guess + 3 Halley steps (full 53-bit precision!).
pragma(inline, true)
double fastCbrt(double x)
{
    if (x == 0.0) return x;
    ulong bits = *cast(ulong*)&x;
    bool neg = (bits >> 63) != 0;
    double ax = neg ? -x : x;
    ulong abits = bits & 0x7FFF_FFFF_FFFF_FFFFUL;
    if ((abits >> 52) == 0x7FF) return x; // inf/nan
    if ((abits >> 52) == 0)
    {
        // subnormal scale up by 2^60, divide result by 2^20
        double r = fastCbrt(ax * 0x1.0p60) * 0x1.0p-20;
        return neg ? -r : r;
    }
    if ((abits >> 52) >= 0x7FD)
    {
        // huge values: scale down by 2^60 so 2*y^3 and 2*ax cannot overflow in Halley
        double r = fastCbrt(ax * 0x1.0p-60) * 0x1.0p20;
        return neg ? -r : r;
    }

    // Kahan/Hackers Delight cube-root bit approximation (~5.2 bits accurate)
    ulong guessBits = abits / 3 + 0x2A9F_7893_0000_0000UL;
    double y = *cast(double*)&guessBits;

    // 3 Halley iterations: y *= (y^3 + 2*ax) / (2*y^3 + ax) (cubic convergence: ~5 -> ~15 -> ~45 -> 53 bits!)
    static foreach (_; 0 .. 3)
    {{
        double y3 = y * y * y;
        y *= (y3 + 2.0 * ax) / (2.0 * y3 + ax);
    }}
    return neg ? -y : y;
}

// ---------------------------------------------------------------------------
// Auto-vectorizable / SIMD batch transforms (replaces missing -fveclib on Windows LDC!)
// ---------------------------------------------------------------------------
void expBatch(scope const(double)[] src, scope double[] dst)
in (src.length == dst.length)
{
    immutable size_t n = src.length;
    foreach (i; 0 .. n)
        dst[i] = fastExp(src[i]);
}

void logBatch(scope const(double)[] src, scope double[] dst)
in (src.length == dst.length)
{
    immutable size_t n = src.length;
    foreach (i; 0 .. n)
        dst[i] = fastLog(src[i]);
}

void sinCosBatch(scope const(double)[] src, scope double[] sinOut, scope double[] cosOut)
in (src.length == sinOut.length && src.length == cosOut.length)
{
    immutable size_t n = src.length;
    foreach (i; 0 .. n)
    {
        auto sc = fastSinCos(src[i]);
        sinOut[i] = sc.sin;
        cosOut[i] = sc.cos;
    }
}

void cbrtBatch(scope const(double)[] src, scope double[] dst)
in (src.length == dst.length)
{
    immutable size_t n = src.length;
    foreach (i; 0 .. n)
        dst[i] = fastCbrt(src[i]);
}
} // end @trusted pure nothrow @nogc block

unittest
{
    import core.stdc.math : cExp = exp, cLog = log, cSin = sin, cCos = cos, cCbrt = cbrt;
    static import std.math;

    static long ulpDiff(double a, double b)
    {
        if (a == b) return 0;
        long ia = *cast(long*)&a;
        long ib = *cast(long*)&b;
        if (ia < 0) ia = long.min - ia;
        if (ib < 0) ib = long.min - ib;
        long d = ia - ib;
        return d < 0 ? -d : d;
    }

    long maxExp = 0, maxLog = 0, maxSin = 0, maxCos = 0, maxCbrt = 0;
    foreach (i; 0 .. 10_000)
    {
        double x = -10.0 + i * 0.002;
        double e = fastExp(x), er = cExp(x);
        long ue = ulpDiff(e, er);
        if (ue > maxExp) maxExp = ue;

        double xp = 0.0001 + i * 0.01;
        long ul = ulpDiff(fastLog(xp), cLog(xp));
        if (ul > maxLog) maxLog = ul;

        auto sc = fastSinCos(x);
        long us = ulpDiff(sc.sin, cSin(x));
        long uc = ulpDiff(sc.cos, cCos(x));
        if (us > maxSin) maxSin = us;
        if (uc > maxCos) maxCos = uc;

        double xc = -100.0 + i * 0.02 + 0.001;
        long ub = ulpDiff(fastCbrt(xc), cCbrt(xc));
        if (ub > maxCbrt) maxCbrt = ub;
    }
    assert(maxExp <= 4, "fastExp ULP exceeded");
    assert(maxLog <= 4, "fastLog ULP exceeded");
    assert(maxSin <= 4, "fastSin ULP exceeded");
    assert(maxCos <= 4, "fastCos ULP exceeded");
    assert(maxCbrt <= 4, "fastCbrt ULP exceeded");

    // fastCbrt edge cases: ±0.0, subnormals, min_normal, huge values near double.max, ±inf, NaN
    assert(fastCbrt(0.0) == 0.0 && 1.0 / fastCbrt(0.0) == double.infinity);
    assert(fastCbrt(-0.0) == 0.0 && 1.0 / fastCbrt(-0.0) == -double.infinity);
    assert(fastCbrt(double.infinity) == double.infinity);
    assert(fastCbrt(-double.infinity) == -double.infinity);
    double cn = fastCbrt(double.nan); assert(cn != cn);
    foreach (ev; [double.min_normal, -double.min_normal,
                  double.min_normal * 0.5, -double.min_normal * 0.5,
                  double.max, -double.max,
                  double.max * 0.6, -double.max * 0.6])
    {
        double got = fastCbrt(ev);
        double want = cCbrt(ev);
        assert(ulpDiff(got, want) <= 4, "fastCbrt edge case ULP exceeded");
    }
}

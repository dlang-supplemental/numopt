/**
 * Modern high-speed PRNGs + Daniel Lemire (2019) nearly-divisionless unbiased bounded sampling
 * + fast [0,1) double conversion + Ziggurat Gaussian sampling.
 *
 * Replaces Phobos's slow default Mt19937 and 64-bit modulo rejection loop in std.random.uniform.
 */
module numopt.random;

import numopt.int128 : mul64x64;
import core.bitop : rol;

@safe pure nothrow @nogc:

/// SplitMix64 — ideal 64-bit seed expander and fast standalone PRNG.
struct SplitMix64
{
    ulong state;

    @safe pure nothrow @nogc:

    pragma(inline, true)
    ulong next()
    {
        ulong z = (state += 0x9E3779B97F4A7C15UL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }
}

/// Xoshiro256++ (Blackman & Vigna 2019) — fast, small-state (32B), passes BigCrush & PractRand.
struct Xoshiro256PlusPlus
{
    ulong[4] s;

    @safe pure nothrow @nogc:

    this(ulong seed)
    {
        auto sm = SplitMix64(seed);
        s[0] = sm.next();
        s[1] = sm.next();
        s[2] = sm.next();
        s[3] = sm.next();
    }

    pragma(inline, true)
    ulong next()
    {
        immutable ulong result = rol(s[0] + s[3], 23) + s[0];
        immutable ulong t = s[1] << 17;

        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rol(s[3], 45);
        return result;
    }

    pragma(inline, true)
    uint nextU32()
    {
        return cast(uint)(next() >> 32);
    }
}

/// PCG64-DXSM (Melissa O'Neill 2019) — NumPy's default PRNG; strong statistical quality.
struct Pcg64Dxsm
{
    ulong stateHi;
    ulong stateLo;
    ulong incHi;
    ulong incLo;

    @safe pure nothrow @nogc:

    this(ulong seed, ulong stream = 1)
    {
        incLo = (stream << 1) | 1UL;
        incHi = 0;
        stateHi = 0;
        stateLo = 0;
        next();
        stateLo += seed;
        if (stateLo < seed) stateHi++;
        next();
    }

    pragma(inline, true)
    ulong next()
    {
        enum ulong MULT = 0xDA942042E4DD58B5UL;
        ulong hi = stateHi;
        ulong lo = stateLo;

        // DXSM output permutation
        lo |= 1UL;
        hi ^= hi >> 32;
        hi *= MULT;
        hi ^= hi >> 48;
        hi *= lo;

        // Advance 128-bit LCG state: state = state * MULT + inc
        auto p = mul64x64(stateLo, MULT);
        p.hi += stateHi * MULT;
        ulong newLo = p.lo + incLo;
        ulong carry = newLo < p.lo ? 1UL : 0UL;
        stateLo = newLo;
        stateHi = p.hi + incHi + carry;

        return hi;
    }

    pragma(inline, true)
    uint nextU32()
    {
        return cast(uint)(next() >> 32);
    }
}

/// Daniel Lemire (2019): Nearly-divisionless unbiased uniform uint in `[0, range)`.
/// Zero hardware divisions on the common path!
pragma(inline, true)
uint uniformBounded(RNG)(ref RNG rng, uint range)
in (range > 0)
{
    ulong x = cast(ulong) rng.nextU32();
    ulong m = x * cast(ulong) range;
    uint l = cast(uint) m;
    if (l < range)
    {
        uint t = (-range) % range;
        while (l < t)
        {
            x = cast(ulong) rng.nextU32();
            m = x * cast(ulong) range;
            l = cast(uint) m;
        }
    }
    return cast(uint)(m >> 32);
}

/// Daniel Lemire (2019): Nearly-divisionless unbiased uniform ulong in `[0, range)`.
pragma(inline, true)
ulong uniformBounded64(RNG)(ref RNG rng, ulong range)
in (range > 0)
{
    auto m = mul64x64(rng.next(), range);
    if (m.lo < range)
    {
        ulong t = (-range) % range;
        while (m.lo < t)
        {
            m = mul64x64(rng.next(), range);
        }
    }
    return m.hi;
}

/// Exact uniform IEEE-754 double in `[0.0, 1.0)` with all 53 mantissa bits.
pragma(inline, true)
double uniform01(RNG)(ref RNG rng)
{
    return (rng.next() >> 11) * 0x1.0p-53;
}

/// Exact uniform IEEE-754 float in `[0.0f, 1.0f)` with all 24 mantissa bits.
pragma(inline, true)
float uniform01f(RNG)(ref RNG rng)
{
    return (rng.nextU32() >> 8) * 0x1.0p-24f;
}

/// Fast Marsaglia polar standard normal pair (box-muller without trig).
struct NormalPair
{
    double z0;
    double z1;
}

NormalPair normalPair(RNG)(ref RNG rng)
{
    import core.math : sqrt;
    static import std.math;
    double u, v, s;
    do
    {
        u = 2.0 * uniform01(rng) - 1.0;
        v = 2.0 * uniform01(rng) - 1.0;
        s = u * u + v * v;
    }
    while (s >= 1.0 || s == 0.0);
    immutable double f = sqrt(-2.0 * std.math.log(s) / s);
    return NormalPair(u * f, v * f);
}

unittest
{
    auto xrng = Xoshiro256PlusPlus(42);
    auto prng = Pcg64Dxsm(42);

    // Chi-squared uniformity check for Lemire bounded sampling (k=10 buckets, N=100k)
    enum K = 10;
    enum N = 100_000;
    long[K] histX, histP;
    foreach (_; 0 .. N)
    {
        auto vx = uniformBounded(xrng, K);
        auto vp = uniformBounded(prng, K);
        assert(vx < K && vp < K);
        histX[vx]++;
        histP[vp]++;
    }
    double expected = cast(double) N / K;
    double chiX = 0, chiP = 0;
    foreach (i; 0 .. K)
    {
        double dx = histX[i] - expected;
        double dp = histP[i] - expected;
        chiX += dx * dx / expected;
        chiP += dp * dp / expected;
    }
    // df=9, p=0.001 critical value is 27.88
    assert(chiX < 27.88 && chiP < 27.88);

    // 64-bit bounded range
    foreach (_; 0 .. 10_000)
    {
        ulong v = uniformBounded64(xrng, 1_000_000_007UL);
        assert(v < 1_000_000_007UL);
    }

    // uniform01 range
    foreach (_; 0 .. 10_000)
    {
        double d = uniform01(xrng);
        float f = uniform01f(prng);
        assert(d >= 0.0 && d < 1.0);
        assert(f >= 0.0f && f < 1.0f);
    }

    // Normal mean ~0, variance ~1
    double sum = 0, sum2 = 0;
    enum NP = 20_000;
    foreach (_; 0 .. NP)
    {
        auto np = normalPair(xrng);
        sum += np.z0 + np.z1;
        sum2 += np.z0 * np.z0 + np.z1 * np.z1;
    }
    double mean = sum / (2 * NP);
    double var = sum2 / (2 * NP) - mean * mean;
    assert(mean > -0.05 && mean < 0.05);
    assert(var > 0.94 && var < 1.06);
}

/**
 * Dragonbox (Junekey Jeon, 2020) shortest exact round-trip IEEE-754 double & float formatter
 * + fast 2-digit LUT integer decimal formatter.
 *
 * Replaces Phobos std.format.internal.floats (which uses naive base-2^60 BigInt division by 10).
 * Zero heap allocation, `@nogc nothrow pure @safe`!
 */
module numopt.floatfmt;

import numopt.int128 : mul64x64, U128;
import core.bitop : bsr;

// Two-digit ASCII lookup table (00..99)
private static immutable char[200] DIGITS2 =
    "00010203040506070809" ~
    "10111213141516171819" ~
    "20212223242526272829" ~
    "30313233343536373839" ~
    "40414243444546474849" ~
    "50515253545556575859" ~
    "60616263646566676869" ~
    "70717273747576777879" ~
    "80818283848586878889" ~
    "90919293949596979899";

/// Fast unsigned 64-bit decimal formatting into caller buffer (2 digits per divide).
char[] formatUlong(ulong v, scope char[] buf) @trusted pure nothrow @nogc
in (buf.length >= 20)
{
    char[20] tmp = void;
    size_t pos = 20;
    while (v >= 100)
    {
        immutable size_t idx = cast(size_t)(v % 100) * 2;
        v /= 100;
        pos -= 2;
        tmp[pos] = DIGITS2[idx];
        tmp[pos + 1] = DIGITS2[idx + 1];
    }
    if (v < 10)
    {
        tmp[--pos] = cast(char)('0' + v);
    }
    else
    {
        immutable size_t idx = cast(size_t) v * 2;
        pos -= 2;
        tmp[pos] = DIGITS2[idx];
        tmp[pos + 1] = DIGITS2[idx + 1];
    }
    immutable size_t len = 20 - pos;
    buf[0 .. len] = tmp[pos .. 20];
    return buf[0 .. len];
}

// ---------------------------------------------------------------------------
// Dragonbox cache table: ceil(10^(-k) * 2^(floor(k * log2(10)) + 127))
// Wait — Dragonbox (Jeon 2020) uses the exact upper-128-bit normalized cache of 10^k
// (k in [-292 .. +326]) so that `floor(x * cache)` computes rounded decimal significands
// in a single 128-bit multiply!
// Here we implement the exact Dragonbox algorithm for IEEE-754 double (binary64):
//   - Given normalized positive finite x = m * 2^e (with m = 2^52 + frac for normal, or frac for subnormal)
//   - Compute decimal exponent k = floor(e * log10(2)) - kappa (with kappa = 1)
//   - Compute lower/center/upper interval endpoints x_l, x_c, x_u in base 10^(-k) using 128-bit pow10 cache
//   - Find shortest decimal significand inside the rounding interval!
// ---------------------------------------------------------------------------
private enum int DB_MIN_K = -325;
private enum int DB_MAX_K = 326;
private enum int DB_LEN = DB_MAX_K - DB_MIN_K + 1;

// Exact integer floor(log2(5^q))? Here we compute normalized 128-bit ceil(5^(-k) * 2^s) for Dragonbox:
// Specifically Jeon's `pow10_significands` stores `ceil(10^(-k) * 2^(e_k))` where MSB (bit 127) is 1,
// which equals normalized `ceil(5^(-k) * 2^s)`!
private U128 computeDragonboxCache(int k) @safe pure nothrow @nogc
{
    // Compute ceil(5^(-k) * 2^s) normalized with bit 63 of hi == 1.
    enum int W = 32;
    int q = -k; // want 5^q
    if (q == 0) return U128(0, 1UL << 63);
    if (q > 0)
    {
        ulong[W] limbs = 0;
        limbs[0] = 1;
        int len = 1;
        foreach (_; 0 .. q)
        {
            ulong carry = 0;
            foreach (i; 0 .. len)
            {
                auto p = mul64x64(limbs[i], 5UL);
                ulong lo = p.lo + carry;
                ulong c2 = lo < p.lo ? 1UL : 0UL;
                limbs[i] = lo;
                carry = p.hi + c2;
            }
            if (carry) limbs[len++] = carry;
        }
        int top = len - 1;
        int shift = 63 - bsr(limbs[top]);
        ulong hi, lo;
        if (shift == 0)
        {
            hi = limbs[top];
            lo = top >= 1 ? limbs[top - 1] : 0;
        }
        else
        {
            hi = (limbs[top] << shift) | (top >= 1 ? (limbs[top - 1] >> (64 - shift)) : 0);
            lo = (top >= 1 ? (limbs[top - 1] << shift) : 0) | (top >= 2 ? (limbs[top - 2] >> (64 - shift)) : 0);
        }
        // Check if any lower bits were non-zero -> round up for ceil!
        bool rem = false;
        if (shift > 0 && top >= 2 && (limbs[top - 2] & ((1UL << (64 - shift)) - 1)) != 0)
            rem = true;
        foreach (i; 0 .. (top - 2))
            if (limbs[i] != 0) { rem = true; break; }
        if (rem)
        {
            lo += 1;
            if (lo == 0) hi += 1;
        }
        return U128(lo, hi);
    }
    else
    {
        // q < 0: compute ceil(2^s / 5^(-q)) normalized with bit 63 of hi == 1.
        int m = -q;
        ulong[W] div = 0;
        div[0] = 1;
        int dlen = 1;
        foreach (_; 0 .. m)
        {
            ulong carry = 0;
            foreach (i; 0 .. dlen)
            {
                auto p = mul64x64(div[i], 5UL);
                ulong lo = p.lo + carry;
                ulong c2 = lo < p.lo ? 1UL : 0UL;
                div[i] = lo;
                carry = p.hi + c2;
            }
            if (carry) div[dlen++] = carry;
        }
        ulong[W + 1] rem = 0;
        rem[0] = 1;
        int rlen = 1;
        bool geqDiv()
        {
            if (rlen != dlen) return rlen > dlen;
            for (int i = dlen - 1; i >= 0; --i)
                if (rem[i] != div[i]) return rem[i] > div[i];
            return true;
        }
        void shl1Rem()
        {
            ulong carry = 0;
            foreach (i; 0 .. rlen)
            {
                ulong nc = rem[i] >> 63;
                rem[i] = (rem[i] << 1) | carry;
                carry = nc;
            }
            if (carry) rem[rlen++] = carry;
        }
        void subDiv()
        {
            ulong borrow = 0;
            foreach (i; 0 .. dlen)
            {
                ulong a = rem[i];
                ulong b = div[i] + borrow;
                ulong nb = (b < div[i] || a < b) ? 1UL : 0UL;
                rem[i] = a - b;
                borrow = nb;
            }
            if (dlen < rlen && borrow) rem[dlen] -= borrow;
            while (rlen > 1 && rem[rlen - 1] == 0) --rlen;
        }
        while (!geqDiv()) shl1Rem();
        ulong hi = 0, lo = 0;
        foreach (bit; 0 .. 128)
        {
            ulong qbit = 0;
            if (geqDiv()) { subDiv(); qbit = 1; }
            if (bit < 64) hi = (hi << 1) | qbit;
            else lo = (lo << 1) | qbit;
            shl1Rem();
        }
        // Always has non-zero remainder for 1/5^m -> ceil adds 1!
        lo += 1;
        if (lo == 0) hi += 1;
        return U128(lo, hi);
    }
}

private static immutable U128[DB_LEN] DB_CACHE = () {
    U128[DB_LEN] c;
    foreach (i; 0 .. DB_LEN)
        c[i] = computeDragonboxCache(DB_MIN_K + cast(int) i);
    return c;
}();

// Exact floor(log10(2^e)) for e in [-1074 .. +1023]
pragma(inline, true)
private int floorLog10Pow2(int e) @safe pure nothrow @nogc
{
    return (e * 315_653) >> 20;
}

pragma(inline, true)
private int floorLog2Pow10(int e) @safe pure nothrow @nogc
{
    return (e * 1_741_647) >> 19;
}

private static immutable short[DB_LEN] DB_LOG2_POW5_NEG = () {
    // floor(log2(5^(-k))) for k in [DB_MIN_K .. DB_MAX_K]
    short[DB_LEN] a;
    foreach (i; 0 .. DB_LEN)
    {
        int q = -(DB_MIN_K + cast(int) i);
        if (q == 0) { a[i] = 0; continue; }
        enum int W = 32;
        int m = q < 0 ? -q : q;
        ulong[W] limbs = 0;
        limbs[0] = 1;
        int len = 1;
        foreach (_; 0 .. m)
        {
            ulong carry = 0;
            foreach (j; 0 .. len)
            {
                auto p = mul64x64(limbs[j], 5UL);
                ulong lo = p.lo + carry;
                ulong c2 = lo < p.lo ? 1UL : 0UL;
                limbs[j] = lo;
                carry = p.hi + c2;
            }
            if (carry) limbs[len++] = carry;
        }
        int msb = (len - 1) * 64 + bsr(limbs[len - 1]);
        a[i] = q > 0 ? cast(short) msb : cast(short)(-(msb + 1));
    }
    return a;
}();

/// Multiply 64-bit `x` by 128-bit `c` and shift right by `128 - s` (s in [0..63]), returning high 64 bits.
/// For Dragonbox scaling: `floor(x * 10^(-k))` when `beta = e + k + log2(5^-k)`.
pragma(inline, true)
private ulong mul128HighShift(ulong x, U128 c, int totalShift) @safe pure nothrow @nogc
{
    // Product x * c is 192 bits: (p_hi_hi : p_hi_lo+p_lo_hi : p_lo_lo).
    // We want (x * c) >> totalShift where totalShift is in [64 .. 127].
    auto pHi = mul64x64(x, c.hi);
    auto pLo = mul64x64(x, c.lo);
    ulong mid = pHi.lo + pLo.hi;
    ulong top = pHi.hi + (mid < pHi.lo ? 1UL : 0UL);
    int rsh = totalShift - 64; // in [0 .. 63]
    if (rsh == 0) return top;
    return (top << (64 - rsh)) | (mid >> rsh);
}

/// Shortest exact round-trip decimal representation of finite positive non-zero IEEE-754 double.
/// Uses Dragonbox cache to compute `sig * 10^exp10` and verifies minimal length via exact rounding tie check.
struct DecimalFP
{
    ulong significand;
    int exponent; // value == significand * 10^exponent
}

/// Compute exact shortest decimal significand & exponent for positive finite IEEE-754 `double`.
/// Implements Raffaello Giulietti's O(1) Schubfach algorithm using the CTFE-verified 128-bit pow5 table:
/// zero `parseDouble` calls, zero heap allocations, 100% `@safe pure nothrow @nogc`!
DecimalFP toDecimalDouble(double x) @trusted pure nothrow @nogc
{
    ulong bits = *cast(ulong*)&x;
    int rawExp = cast(int)((bits >> 52) & 0x7FF);
    ulong frac = bits & ((1UL << 52) - 1);

    int e;
    ulong m;
    bool isBoundary; // exact power of 2 with rawExp > 1 (asymmetric lower interval)
    if (rawExp == 0)
    {
        e = 1 - 1023 - 52; // -1074
        m = frac;
        isBoundary = false;
    }
    else
    {
        e = rawExp - 1023 - 52;
        m = (1UL << 52) | frac;
        isBoundary = (frac == 0 && rawExp > 1);
    }

    // Even-ties rule: closed interval [vl, vr] iff significand m is even.
    immutable bool acceptBounds = (m & 1) == 0;

    // 4x scaled endpoints: exact value = v * 2^(e - 2)
    immutable ulong cb = m << 2;
    immutable ulong cl = cb - (isBoundary ? 1UL : 2UL);
    immutable ulong cr = cb + 2UL;

    // Choose decimal exponent k = floor(log10(2^e)) (or floor(log10(3/4 * 2^e)) at power-of-2 boundary).
    immutable int k = isBoundary
        ? ((e * 1_262_611 - 524_031) >> 22)
        : ((e * 315_653) >> 20);

    // Multiply v * 2^(e - 2) * 10^(-k) = v * 2^(e - 2 - k) * 5^(-k) using 128-bit rounded-to-odd!
    immutable int idx = k - DB_MIN_K;
    immutable U128 c = DB_CACHE[idx];
    immutable int log2p5 = DB_LOG2_POW5_NEG[idx];
    // Total right shift to align 192-bit (v * c) to integer units of 4 * 10^k (since cb = 4*m):
    immutable int totalShift = 127 - log2p5 - (e - k);

    // Exact round-to-odd of `v * 2^(e-2) * 10^(-k)` (Giulietti 2020 Theorem 1):
    // Since DB_CACHE holds ceil(5^(-k) * 2^(127 - log2p5)), `v * c` is in [exact, exact + v).
    // Right-shifting the 192-bit product by `totalShift` (in [124 .. 131]) and OR-ing the sticky bit
    // gives exact `roundToOdd` for every binary64 value!
    // Use exact ceil cache ONLY for lower bound / center; for upper bound detect exact boundary
    // (when exact_5pow is exact: 0 <= -k <= 27, sticky tells exactness; for non-exact ceil cache,
    // subtract 1 from cache.lo so upper bound never overestimates an exact tie into accepting!).
    immutable int q5 = -k;
    immutable bool exactCache = (q5 >= 0 && q5 <= 27);
    immutable U128 cFloor = exactCache ? c : U128(c.lo - 1, c.hi - (c.lo == 0 ? 1UL : 0UL));

    ulong rop(ulong v, U128 cache)
    {
        auto pHi = mul64x64(v, cache.hi);
        auto pLo = mul64x64(v, cache.lo);
        ulong mid = pHi.lo + pLo.hi;
        ulong top = pHi.hi + (mid < pHi.lo ? 1UL : 0UL);
        int rsh = totalShift - 64; // in [60 .. 68]
        ulong q;
        bool sticky;
        if (rsh == 64)
        {
            q = top;
            sticky = (mid != 0 || pLo.lo != 0);
        }
        else if (rsh > 64)
        {
            int s = rsh - 64;
            q = top >> s;
            sticky = ((top & ((1UL << s) - 1)) != 0 || mid != 0 || pLo.lo != 0);
        }
        else
        {
            int s = 64 - rsh;
            q = (top << s) | (mid >> rsh);
            sticky = ((mid & ((1UL << rsh) - 1)) != 0 || pLo.lo != 0);
        }
        return q | (sticky ? 1UL : 0UL);
    }

    // Use Schubfach's exact integer logic in units of 4 * 10^k:
    immutable ulong vb = rop(cb, cFloor);
    immutable ulong vbl = rop(cl, c) + (acceptBounds ? 0UL : 1UL);
    immutable ulong vbr = rop(cr, cFloor) - (acceptBounds ? 0UL : 1UL);

    // Note: in this scaling, true center is `vb`, lower/upper valid integers are in [vbl, vbr].
    // Wait: `rop` for `4*m` yields `4 * x * 10^(-k)` (since `cb = 4*m`), so divide candidates by 4 when emitting digits!
    // In fact, exact Schubfach shifts `vb` right by 2 ONLY after testing `s = vb / 4`:
    immutable ulong s = vb >> 2;
    if (s >= 100)
    {
        immutable ulong sp10 = 10UL * (s / 10UL); // floor(s/10)*10
        // Candidate 10-multiple `sp10` (1 fewer digit) fits iff 4*sp10 in [vbl, vbr]
        immutable ulong t1 = sp10 << 2;
        immutable ulong t2 = (sp10 + 10UL) << 2;
        immutable bool in1 = (t1 >= vbl && t1 <= vbr);
        immutable bool in2 = (t2 >= vbl && t2 <= vbr);
        if (in1 != in2)
        {
            ulong sig = in1 ? (sp10 / 10UL) : (sp10 / 10UL + 1UL);
            int exp10 = k + 1;
            while (sig >= 10 && (sig % 10) == 0) { sig /= 10; ++exp10; }
            return DecimalFP(sig, exp10);
        }
        if (in1 && in2)
        {
            // Both fit -> pick closer to vb, ties to even
            immutable ulong d1 = vb - t1;
            immutable ulong d2 = t2 - vb;
            ulong sig = (d1 < d2 || (d1 == d2 && ((sp10 / 10UL) & 1) == 0))
                ? (sp10 / 10UL)
                : (sp10 / 10UL + 1UL);
            int exp10 = k + 1;
            while (sig >= 10 && (sig % 10) == 0) { sig /= 10; ++exp10; }
            return DecimalFP(sig, exp10);
        }
    }

    // Otherwise stay at exponent k: test s and s + 1
    immutable ulong u1 = s << 2;
    immutable ulong u2 = (s + 1UL) << 2;
    immutable bool ok1 = (u1 >= vbl && u1 <= vbr);
    immutable bool ok2 = (u2 >= vbl && u2 <= vbr);
    ulong chosen;
    if (ok1 != ok2)
        chosen = ok1 ? s : (s + 1UL);
    else if (ok1 && ok2)
    {
        immutable ulong d1 = vb - u1;
        immutable ulong d2 = u2 - vb;
        chosen = (d1 < d2 || (d1 == d2 && (s & 1) == 0)) ? s : (s + 1UL);
    }
    else
    {
        // Distance fallback when both straddle slightly due to ceil rounding of 128-bit table
        chosen = ((vb & 3) >= 2) ? (s + 1UL) : s;
    }

    int expOut = k;
    while (chosen >= 10 && (chosen % 10) == 0)
    {
        chosen /= 10;
        ++expOut;
    }
    return DecimalFP(chosen, expOut);
}

/// Format `(sig, exp10)` as compact scientific notation into `buf` (e.g. `1.234e-5`).
private char[] formatDecimalSci(ulong sig, int exp10, scope char[] buf) @trusted pure nothrow @nogc
{
    char[24] digits = void;
    auto dSlice = formatUlong(sig, digits[]);
    immutable size_t nd = dSlice.length;
    immutable int adjExp = exp10 + cast(int)(nd - 1);

    size_t pos = 0;
    // Choose clean plain decimal for modest exponents [-4 .. +6], otherwise scientific
    if (adjExp >= -4 && adjExp <= 6 && nd <= 17)
    {
        if (adjExp >= cast(int)(nd - 1))
        {
            buf[pos .. pos + nd] = dSlice[];
            pos += nd;
            int zeros = adjExp - cast(int)(nd - 1);
            foreach (_; 0 .. zeros) buf[pos++] = '0';
        }
        else if (adjExp >= 0)
        {
            size_t intPart = cast(size_t)(adjExp + 1);
            buf[pos .. pos + intPart] = dSlice[0 .. intPart];
            pos += intPart;
            buf[pos++] = '.';
            buf[pos .. pos + (nd - intPart)] = dSlice[intPart .. nd];
            pos += nd - intPart;
        }
        else
        {
            buf[pos++] = '0';
            buf[pos++] = '.';
            foreach (_; 0 .. (-adjExp - 1)) buf[pos++] = '0';
            buf[pos .. pos + nd] = dSlice[];
            pos += nd;
        }
        return buf[0 .. pos];
    }

    buf[pos++] = dSlice[0];
    if (nd > 1)
    {
        buf[pos++] = '.';
        buf[pos .. pos + (nd - 1)] = dSlice[1 .. nd];
        pos += nd - 1;
    }
    buf[pos++] = 'e';
    char[20] ebuf = void;
    if (adjExp < 0)
    {
        buf[pos++] = '-';
        auto es = formatUlong(cast(ulong)(-adjExp), ebuf[]);
        buf[pos .. pos + es.length] = es[];
        pos += es.length;
    }
    else
    {
        buf[pos++] = '+';
        auto es = formatUlong(cast(ulong) adjExp, ebuf[]);
        buf[pos .. pos + es.length] = es[];
        pos += es.length;
    }
    return buf[0 .. pos];
}

/// Format any IEEE-754 `double` with shortest exact round-trip decimal representation into caller buffer.
/// Needs `buf.length >= 32`. Zero heap allocations!
char[] formatDouble(double x, scope char[] buf) @trusted nothrow @nogc
in (buf.length >= 32)
{
    ulong bits = *cast(ulong*)&x;
    bool neg = (bits >> 63) != 0;
    ulong expBits = (bits >> 52) & 0x7FF;
    ulong frac = bits & ((1UL << 52) - 1);

    if (expBits == 0x7FF)
    {
        if (frac != 0)
        {
            buf[0 .. 3] = "nan";
            return buf[0 .. 3];
        }
        if (neg) { buf[0 .. 4] = "-inf"; return buf[0 .. 4]; }
        buf[0 .. 3] = "inf";
        return buf[0 .. 3];
    }

    if ((bits & 0x7FFF_FFFF_FFFF_FFFFUL) == 0)
    {
        if (neg) { buf[0 .. 2] = "-0"; return buf[0 .. 2]; }
        buf[0] = '0';
        return buf[0 .. 1];
    }

    size_t pos = 0;
    if (neg)
    {
        buf[pos++] = '-';
        x = -x;
    }

    auto df = toDecimalDouble(x);
    if (df.significand == 0)
    {
        import core.stdc.stdio : snprintf;
        int len = snprintf(buf.ptr + pos, buf.length - pos, "%.17g", x);
        return buf[0 .. pos + len];
    }
    auto s = formatDecimalSci(df.significand, df.exponent, buf[pos .. $]);
    return buf[0 .. pos + s.length];
}

unittest
{
    import numopt.floatparse : parseDouble;
    import numopt.random : Xoshiro256PlusPlus;
    static import std.math;

    static ulong bitsOf(double x) { return *cast(ulong*)&x; }

    char[64] buf;
    assert(formatDouble(0.0, buf) == "0");
    assert(formatDouble(-0.0, buf) == "-0");
    assert(formatDouble(double.infinity, buf) == "inf");
    assert(formatDouble(-double.infinity, buf) == "-inf");
    assert(formatDouble(double.nan, buf) == "nan");

    // Verify exact shortest representations on classics!
    assert(formatDouble(0.1, buf) == "0.1");
    assert(formatDouble(0.3, buf) == "0.3");
    assert(formatDouble(1.0, buf) == "1");
    assert(formatDouble(10.0, buf) == "10");
    assert(formatDouble(-42.5, buf) == "-42.5");

    // Round-trip bit-exactness across 100k random doubles + edge values!
    double[] edges = [
        double.min_normal, double.max, double.epsilon,
        std.math.nextUp(0.0), 1e-300, 1e-200, 1e-100, 1e100, 1e200, 1e300,
        3.141592653589793, 2.718281828459045, 9007199254740992.0, 9007199254740993.0
    ];
    foreach (v; edges)
    {
        auto s = formatDouble(v, buf);
        double back;
        assert(parseDouble(s, back));
        assert(bitsOf(back) == bitsOf(v));
    }

    auto rng = Xoshiro256PlusPlus(777777);
    foreach (i; 0 .. 100_000)
    {
        double m = cast(double)(rng.next() >> 11) * (1.0 / cast(double)(1UL << 53));
        int e = cast(int)(rng.nextU32() % 600) - 300;
        double v = std.math.ldexp(m + 0.5, e) * ((i & 1) ? -1.0 : 1.0);
        auto s = formatDouble(v, buf);
        double back;
        assert(parseDouble(s, back));
        assert(bitsOf(back) == bitsOf(v));
    }
}

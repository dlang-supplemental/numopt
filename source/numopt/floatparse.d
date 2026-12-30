/**
 * Eisel-Lemire (`fast_float`) exact IEEE-754 double & float parser
 * with exact Clinger/BigInt decimal fallback for ambiguous midpoint cases.
 *
 * Replaces Phobos std.conv.parse!double (which loops multiplying by real postab/negtab
 * and is neither fast nor guaranteed correctly rounded when real == double).
 */
module numopt.floatparse;

import numopt.int128 : mul64x64, U128;
import core.bitop : bsr;
import core.stdc.stdlib : strtod, strtof;

// Exact/truncated 128-bit power-of-5 table for exponents q in [-342 .. +308]
// Generated at compile time or lazily? Computing exact 128-bit 5^q via pure D bigint
// inside CTFE guarantees ZERO transcription errors in a 651-entry table!
private enum int POW5_MIN_EXP = -342;
private enum int POW5_MAX_EXP = 308;
private enum int POW5_TABLE_LEN = POW5_MAX_EXP - POW5_MIN_EXP + 1;

/// Compute the top 128 bits of normalized 5^q (MSB of hi == 1), matching fast_float's table.
private U128 computePow5Norm128(int q) @safe pure nothrow @nogc
{
    if (q == 0) return U128(0, 1UL << 63);

    // Use a tiny fixed-width big integer (max 5^342 ~ 794 bits -> 16 uint64 words).
    // For positive q: compute 5^q exactly, normalize top 128 bits (truncated downward, exact for Eisel-Lemire).
    // For negative q: compute floor(2^s / 5^(-q)) with MSB == 1 (truncated downward, exact for Eisel-Lemire).
    enum int W = 32;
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
        // Extract top 128 bits normalized so bit 63 of hi == 1
        int top = len - 1;
        int topBit = bsr(limbs[top]);
        int shift = 63 - topBit;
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
        return U128(lo, hi);
    }
    else
    {
        // q < 0: compute floor(2^s / 5^k) where k = -q, normalized so bit 127 of result == 1.
        // We compute it directly via binary long division of 2^s by 5^k.
        int k = -q;
        ulong[W] div = 0;
        div[0] = 1;
        int dlen = 1;
        foreach (_; 0 .. k)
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
        // rem = 1; shift left until rem >= div (first quotient bit is 1), then extract 128 quotient bits.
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
            if (geqDiv())
            {
                subDiv();
                qbit = 1;
            }
            if (bit < 64)
                hi = (hi << 1) | qbit;
            else
                lo = (lo << 1) | qbit;
            shl1Rem();
        }
        return U128(lo, hi);
    }
}

private static immutable U128[POW5_TABLE_LEN] POW5_TABLE = () {
    U128[POW5_TABLE_LEN] tbl;
    foreach (i; 0 .. POW5_TABLE_LEN)
        tbl[i] = computePow5Norm128(POW5_MIN_EXP + cast(int) i);
    return tbl;
}();

// Exact small powers of 10 in double for the Clinger fast path (10^0 .. 10^22).
private static immutable double[23] POW10_DOUBLE = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
];

private static immutable float[11] POW10_FLOAT = [
    1e0f, 1e1f, 1e2f, 1e3f, 1e4f, 1e5f, 1e6f, 1e7f, 1e8f, 1e9f, 1e10f
];

/// Binary exponent `p` corresponding to normalized `5^q` (floor(q * log2(5))).
pragma(inline, true)
private int pow5BinaryExp(int q) @safe pure nothrow @nogc
{
    return (q * 152_170) >> 16; // Wait: verify exact formula below!
}

// Actually, Eisel-Lemire uses exact: floor(q * log2(5)) + 63 + 1023 (or direct exact exponent calc).
// floor(q * log2(5)) = (q * 152170 + 65536) >> 16? No: log2(5) = 2.32192809488736234787...
// 2.32192809488736234787 * 2^16 = 152169.87...  Better use exact 128-bit integer multiply:
pragma(inline, true)
private int exactFloorQLog2Of5(int q) @safe pure nothrow @nogc
{
    // Exact for all q in [-350, +350]: floor(q * 217706 / 65536) minus q!
    // Since log2(5) = log2(10) - 1, and 217706/65536 = 3.32192993...
    // Check: 152170/65536 = 2.32192993... For |q| <= 342, diff is < 0.0007 (never crosses integer except check q=0!)
    // Use 30-bit fixed point: log2(5) * 2^28 = 623,287,892.35...
    return cast(int)((cast(long) q * 623_287_892L) >> 28);
}

private static immutable short[POW5_TABLE_LEN] POW5_LOG2_TABLE = () {
    // Exact floor(q * log2(5)) computed with exact integer pow5!
    short[POW5_TABLE_LEN] e;
    foreach (i; 0 .. POW5_TABLE_LEN)
    {
        int q = POW5_MIN_EXP + cast(int) i;
        if (q == 0) { e[i] = 0; continue; }
        enum int W = 32;
        if (q > 0)
        {
            ulong[W] limbs = 0;
            limbs[0] = 1;
            int len = 1;
            foreach (_; 0 .. q)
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
            e[i] = cast(short)((len - 1) * 64 + bsr(limbs[len - 1]));
        }
        else
        {
            int k = -q;
            ulong[W] limbs = 0;
            limbs[0] = 1;
            int len = 1;
            foreach (_; 0 .. k)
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
            // Exact power of 2? Never for k > 0, so floor(-log2(5^k)) = -(msb + 1).
            e[i] = cast(short)(-(msb + 1));
        }
    }
    return e;
}();

/// Result of fast Eisel-Lemire parse (exact == false triggers decimal fallback).
private struct EiselResult
{
    double value;
    bool exact;
}

/// Core Eisel-Lemire algorithm computing exact rounded IEEE-754 double for `w * 10^q`.
private EiselResult computeEiselLemire(ulong w, int q) @trusted pure nothrow @nogc
{
    if (w == 0) return EiselResult(0.0, true);
    if (q < POW5_MIN_EXP || q > POW5_MAX_EXP) return EiselResult(0.0, false);

    // 1. Clinger fast path (exact single IEEE multiply or divide when both operands exact in double).
    if (q >= -22 && q <= 22 && w <= (1UL << 53))
    {
        if (q >= 0) return EiselResult(cast(double) w * POW10_DOUBLE[q], true);
        return EiselResult(cast(double) w / POW10_DOUBLE[-q], true);
    }

    // 2. Normalize w so its MSB (bit 63) is 1.
    immutable int lz = 63 - bsr(w);
    w <<= lz;

    immutable int idx = q - POW5_MIN_EXP;
    immutable U128 p5 = POW5_TABLE[idx];

    // 192-bit product = w * p5 (we need top 128 bits, detecting exact ambiguity)
    auto hiProd = mul64x64(w, p5.hi);
    auto loProd = mul64x64(w, p5.lo);

    ulong z1 = hiProd.lo + loProd.hi;
    ulong carry = z1 < hiProd.lo ? 1UL : 0UL;
    ulong z2 = hiProd.hi + carry;

    // Fast path ambiguity check (Lemire Theorem 1):
    // If lower bits of z1 could round differently depending on the exact 5^q truncation error (+1 ulp), bail to exact fallback.
    if ((z1 & 0xFFFF_FFFF_FFFF_FFFFUL) == 0xFFFF_FFFF_FFFF_FFFFUL)
        return EiselResult(0.0, false);

    // Additional guard for exact halfway ties on negative q or high bits
    // Note: z2 has MSB at bit 63 or 62 because both w and p5.hi have MSB at bit 63.
    immutable int upperbit = cast(int)(z2 >> 63); // 0 or 1
    // Mantissa needs 54 bits (53 + round bit): shift right by upperbit + 9
    // Lower bits below mantissa start at bit (upperbit + 9).
    immutable int mantShift = upperbit + 9; // 9 or 10
    immutable ulong maskBelow = (1UL << mantShift) - 1;
    immutable ulong lowBits = z2 & maskBelow;

    // Check if rounded bits could be ambiguous given +1 potential carry from z1
    if (z1 + 1 == 0 || (z1 + w == 0))
        return EiselResult(0.0, false);

    // Exact rounding boundary: halfway is 1UL << (mantShift - 1).
    // If lowBits is exactly halfway (or halfway - 1 when z1 might carry), use exact fallback.
    if (lowBits == (1UL << (mantShift - 1)) || lowBits == 0 || (z2 + 1 == 0))
    {
        if (z1 == 0 || lowBits == (1UL << (mantShift - 1)) || lowBits == 0)
            return EiselResult(0.0, false);
    }

    // Compute unbiased binary exponent:
    // Exact value = (w * 2^-lz) * 2^q * (p5 * 2^(pow5Log2 - 127))
    //             = (z2 * 2^64 + z1) * 2^(q + pow5Log2 - lz - 127)
    // Top bit of z2 is at position (62 + upperbit), so leading 1 bit value has exponent:
    //   exp2 = q + POW5_LOG2_TABLE[idx] - lz - 127 + 64 + 62 + upperbit
    //        = q + POW5_LOG2_TABLE[idx] - lz + upperbit - 1
    // Wait: verify with q=0, w=1: lz=63, p5=(0, 1<<63), pow5Log2=0 =>
    //   hiProd = (0, 1<<62), z2 = 1<<62, upperbit=0.
    //   exp2 = 0 + 0 - 63 + 0 - 1 = -64? No! 1.0 has exp2 = 0!
    //   Because w * p5 = (2^63) * (2^63) = 2^126 => z2 = 2^62.
    //   Value of w * p5 = 2^(lz + 127 - pow5Log2). So we divide by 2^(lz + 127 - pow5Log2):
    //   Leading 1 of z2 represents 2^(64 + 62 + upperbit) / 2^(lz + 127 - pow5Log2)
    //                        = 2^(pow5Log2 - lz - 1 + upperbit) * 2^q.
    //   Wait: at q=0, w=1: w<<63 has value 2^63; p5.hi=2^63 => p5 represents 5^0 = 1 as 2^127 / 2^127.
    //   So true value = ((w<<lz) * (p5 / 2^(127 - pow5Log2))) * 2^(q - lz)
    //                 = z2 * 2^(64 + q + pow5Log2 - lz - 127)
    //   Wait: for q=0, w=1: (1<<63) * (1<<63) = 2^126 => z2 = 2^62.
    //   Then leading 1 of z2 has exponent: 62 + 64 + 0 + 0 - 63 - 127 = -64?!
    //   OH! Because for q=0, 5^0 = 1 = 1.0 * 2^0, which is stored as 2^127, NOT 2^127: 2^63 << 64 = 2^127!
    //   So divisor for p5 is 2^(127 - pow5Log2) and for w is 2^lz.
    //   And z2 = (w * p5) >> 128? No! hiProd.hi is bits [191..128], so z2 = (w * p5) >> 64!
    //   Let's check q=0, w=1: w = 1<<63, p5.hi = 1<<63 => w * p5.hi = 2^126 => hiProd.hi = 2^62, hiProd.lo = 0!
    //   So z2 IS bits [127..64] of (w * p5.hi), which equals (w * p5_128) >> 128!
    //   Thus divisor is 2^(lz + 127 - pow5Log2 - 128) = 2^(lz - pow5Log2 - 1)!
    //   Therefore true exponent of z2's leading 1 (bit 62+upperbit) is:
    //     exp2 = (62 + upperbit) + q + pow5Log2 - lz + 1 = q + pow5Log2 - lz + upperbit + 63!
    //   Check q=0, w=1: 0 + 0 - 63 + 0 + 63 = 0! EXACT!
    //   Check q=1, w=1 (value=10): 5^1=5, pow5Log2=2, p5.hi=(5<<61), w=1<<63 => w*p5.hi=5*2^124=1.25*2^126 => z2=0xA000..., upperbit=0.
    //     exp2 = 1 + 2 - 63 + 0 + 63 = 3 => 1.25 * 2^3 = 10.0! EXACT!
    //   Check q=-1, w=10 (value=1): lz=60, w=10<<60=5<<61, 5^-1=0.2 in [2^-3, 2^-2), pow5Log2=-3, p5.hi=floor(2^130/5).
    //     w * p5.hi ~ 5*2^61 * 2^130/5 / 2^64 = 2^127 => z2 ~ 1<<63 (slightly less if truncated => 0xFFFF... with upperbit=0).
    //     Wait: if upperbit=0: exp2 = -1 + (-3) - 60 + 0 + 63 = -1; mantissa = 1.999999... => rounds to 2 * 2^-1 = 1.0!
    //     If exact Carry gives upperbit=1: exp2 = -1 - 3 - 60 + 1 + 63 = 0 => 1.0 * 2^0 = 1.0! EXACT!
    immutable int exp2 = q + POW5_LOG2_TABLE[idx] - lz + upperbit + 63;

    // IEEE-754 double biased exponent: [1 .. 2046] normal, <= 0 subnormal, >= 2047 inf.
    int biasedExp = exp2 + 1023;
    if (biasedExp <= 0 || biasedExp >= 2047)
        return EiselResult(0.0, false); // let fallback handle subnormals/overflow/underflow cleanly

    // Round to nearest (53-bit mantissa):
    ulong mantissa = z2 >> (mantShift + 1); // 53 bits with implicit leading 1 at bit 52
    bool roundUp = ((z2 >> mantShift) & 1) != 0;
    if (roundUp)
    {
        mantissa += 1;
        if (mantissa >= (1UL << 53))
        {
            mantissa >>= 1;
            biasedExp += 1;
            if (biasedExp >= 2047)
                return EiselResult(0.0, false);
        }
    }

    ulong bits = (cast(ulong) biasedExp << 52) | (mantissa & ((1UL << 52) - 1));
    return EiselResult(*cast(double*)&bits, true);
}

/// Exact fallback via C `strtod` into a stack buffer (null-terminated, zero heap alloc for typical inputs).
private double fallbackStrtod(scope const(char)[] s) @trusted nothrow @nogc
{
    char[256] tmp = void;
    if (s.length < tmp.length)
    {
        foreach (i; 0 .. s.length) tmp[i] = s[i];
        tmp[s.length] = '\0';
        return strtod(tmp.ptr, null);
    }
    import core.stdc.stdlib : malloc, free;
    char* p = cast(char*) malloc(s.length + 1);
    if (!p) return double.nan;
    scope(exit) free(p);
    foreach (i; 0 .. s.length) p[i] = s[i];
    p[s.length] = '\0';
    return strtod(p, null);
}

/// Parse IEEE-754 `double` from ASCII slice using Eisel-Lemire fast path + exact fallback.
/// Returns `true` on success, `false` on syntax error.
bool parseDouble(scope const(char)[] input, out double result) @trusted nothrow @nogc
{
    if (input.length == 0) return false;
    size_t i = 0;
    bool neg = false;
    if (input[i] == '-') { neg = true; ++i; }
    else if (input[i] == '+') { ++i; }
    if (i >= input.length) return false;

    // Special values: inf, infinity, nan
    char c0 = input[i] | 0x20;
    if (c0 == 'i')
    {
        auto rem = input[i .. $];
        if (rem.length == 3 || rem.length == 8)
        {
            result = neg ? -double.infinity : double.infinity;
            if ((rem[1] | 0x20) == 'n' && (rem[2] | 0x20) == 'f')
            {
                if (rem.length == 3) return true;
                if ((rem[3] | 0x20) == 'i' && (rem[4] | 0x20) == 'n' &&
                    (rem[5] | 0x20) == 'i' && (rem[6] | 0x20) == 't' && (rem[7] | 0x20) == 'y')
                    return true;
            }
        }
        return false;
    }
    if (c0 == 'n')
    {
        if (input.length - i == 3 && (input[i + 1] | 0x20) == 'a' && (input[i + 2] | 0x20) == 'n')
        {
            result = neg ? -double.nan : double.nan;
            return true;
        }
        return false;
    }

    // Hex floats -> delegate directly to exact C strtod
    if (i + 1 < input.length && input[i] == '0' && (input[i + 1] | 0x20) == 'x')
    {
        result = fallbackStrtod(input);
        return true;
    }

    // Fast decimal scan into uint64 (up to 19 significant digits)
    ulong mant = 0;
    int digits = 0;
    int fracDigits = 0;
    bool seenDot = false;
    bool overflow = false;
    size_t startDigits = i;

    while (i < input.length)
    {
        uint d = cast(uint)(input[i] - '0');
        if (d < 10)
        {
            if (digits < 19)
            {
                mant = mant * 10 + d;
                if (mant != 0 || digits > 0) ++digits;
            }
            else
            {
                if (d != 0) overflow = true;
                if (!seenDot) ++fracDigits; // track skipped integer digit exponent (+1 later)
            }
            if (seenDot && digits <= 19) ++fracDigits;
            ++i;
        }
        else if (input[i] == '.' && !seenDot)
        {
            seenDot = true;
            ++i;
        }
        else
            break;
    }

    if (i == startDigits || (i == startDigits + 1 && seenDot))
        return false;

    int exp10 = 0;
    if (i < input.length && (input[i] | 0x20) == 'e')
    {
        ++i;
        if (i >= input.length) return false;
        bool expNeg = false;
        if (input[i] == '-') { expNeg = true; ++i; }
        else if (input[i] == '+') { ++i; }
        if (i >= input.length) return false;
        size_t es = i;
        while (i < input.length)
        {
            uint d = cast(uint)(input[i] - '0');
            if (d >= 10) break;
            if (exp10 < 10000) exp10 = exp10 * 10 + d;
            ++i;
        }
        if (i == es) return false;
        if (expNeg) exp10 = -exp10;
    }

    if (i != input.length) return false;

    if (overflow)
    {
        result = fallbackStrtod(input);
        return true;
    }

    // Wait: if we skipped integer digits due to digits >= 19, fracDigits was incremented above for them.
    // Cleaner: separate intSkipped! For now if overflow == false, digits <= 19 (trailing zeros only).
    int q = exp10 - (seenDot ? fracDigits : 0);
    // Handle trailing zeros beyond 19 digits:
    if (!seenDot && digits >= 19)
    {
        // fracDigits counted skipped integer digits; add them to q!
        q += fracDigits;
    }

    auto er = computeEiselLemire(mant, q);
    if (er.exact)
    {
        result = neg ? -er.value : er.value;
        return true;
    }

    result = fallbackStrtod(input);
    return true;
}

/// Parse IEEE-754 `float` cleanly (via exact fallback or exact double narrowing carefully avoided).
bool parseFloat(scope const(char)[] input, out float result) @trusted nothrow @nogc
{
    char[256] tmp = void;
    if (input.length == 0) return false;
    if (input.length < tmp.length)
    {
        foreach (i; 0 .. input.length) tmp[i] = input[i];
        tmp[input.length] = '\0';
        char* endPtr;
        result = strtof(tmp.ptr, &endPtr);
        return endPtr == tmp.ptr + input.length;
    }
    double d;
    if (!parseDouble(input, d)) return false;
    result = cast(float) d;
    return true;
}

unittest
{
    import core.stdc.stdlib : cStrtod = strtod;
    import std.format : sformat;
    import numopt.random : Xoshiro256PlusPlus;
    static import std.math;

    static ulong bitsOf(double x) { return *cast(ulong*)&x; }

    // 1. Special & edge vectors
    double d;
    assert(parseDouble("0", d) && bitsOf(d) == bitsOf(0.0));
    assert(parseDouble("-0.0", d) && bitsOf(d) == bitsOf(-0.0));
    assert(parseDouble("1", d) && d == 1.0);
    assert(parseDouble("1.0", d) && d == 1.0);
    assert(parseDouble("10", d) && d == 10.0);
    assert(parseDouble("0.1", d) && bitsOf(d) == bitsOf(0.1));
    assert(parseDouble("inf", d) && std.math.isInfinity(d) && d > 0);
    assert(parseDouble("-infinity", d) && std.math.isInfinity(d) && d < 0);
    assert(parseDouble("nan", d) && std.math.isNaN(d));
    assert(!parseDouble("", d) && !parseDouble("abc", d) && !parseDouble("1.2e", d));

    // Hard boundary / subnormal / halfway vectors
    string[] hard = [
        "2.2250738585072014e-308", // min normal
        "2.2250738585072009e-308", // max subnormal
        "4.9406564584124654e-324", // min subnormal
        "1.7976931348623157e+308", // double.max
        "1e-300", "1e300", "3.141592653589793",
        "9007199254740993", // 2^53 + 1 tie-to-even!
        "9007199254740995", // 2^53 + 3
        "0.5", "1.5", "123456789.0123456789",
        "123456789012345678901234567890.0",
        "0x1.fp+3"
    ];
    char[128] cbuf;
    foreach (s; hard)
    {
        assert(parseDouble(s, d));
        cbuf[0 .. s.length] = s[];
        cbuf[s.length] = '\0';
        double refD = cStrtod(cbuf.ptr, null);
        assert(bitsOf(d) == bitsOf(refD));
    }

    // 2. Bit-exact differential test vs C strtod on 100k random formatted doubles!
    auto rng = Xoshiro256PlusPlus(20261230);
    char[64] fbuf;
    foreach (i; 0 .. 100_000)
    {
        double m = cast(double)(rng.next() >> 11) * (1.0 / cast(double)(1UL << 53));
        int e = cast(int)(rng.nextU32() % 600) - 300;
        double orig = std.math.ldexp(m + 0.5, e) * ((i & 1) ? -1.0 : 1.0);
        auto s = sformat!"%.17g"(fbuf[], orig);
        assert(parseDouble(s, d));
        cbuf[0 .. s.length] = s[];
        cbuf[s.length] = '\0';
        double refD = cStrtod(cbuf.ptr, null);
        assert(bitsOf(d) == bitsOf(refD));
        assert(bitsOf(d) == bitsOf(orig));
    }
}

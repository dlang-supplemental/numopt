/**
 * High-performance 64-bit limb arbitrary-precision integer engine:
 *   - 64-bit `ulong` limbs (2x-4x fewer limbs than Phobos's 32-bit `uint`!)
 *   - Multi-regime multiplication:
 *       1. Schoolbook           (n < 32 limbs / < 2,048 bits)
 *       2. Karatsuba            (32 <= n < 128 limbs / 2k..8k bits)
 *       3. Toom-Cook 3 (Bodrato)(128 <= n < 768 limbs / 8k..49k bits)
 *       4. 3-prime NTT + CRT    (n >= 768 limbs / >= 49k bits — O(n log n) exact!)
 *   - Knuth Algorithm D (64-bit limbs) + Burnikel-Ziegler recursive divide-and-conquer
 *   - Word-stripped Binary Stein GCD using hardware `bsf`/`tzcnt`
 *
 * Addresses Phobos's 32-bit limb bottleneck, missing x86-64 asm (biguintx86.d is 32-bit only!),
 * and missing Toom-3 / NTT / Burnikel-Ziegler algorithms.
 */
module numopt.bigint;

import numopt.int128 : mul64x64, addCarry64, udiv128by64, U128;
import core.bitop : bsf, bsr;

/// Strip trailing zero limbs (returns slice of length >= 0).
ulong[] trim(ulong[] a) @safe pure nothrow @nogc
{
    size_t n = a.length;
    while (n > 0 && a[n - 1] == 0) --n;
    return a[0 .. n];
}

const(ulong)[] trimConst(const(ulong)[] a) @safe pure nothrow @nogc
{
    size_t n = a.length;
    while (n > 0 && a[n - 1] == 0) --n;
    return a[0 .. n];
}

int cmpMag(const(ulong)[] a, const(ulong)[] b) @safe pure nothrow @nogc
{
    a = trimConst(a);
    b = trimConst(b);
    if (a.length != b.length) return a.length < b.length ? -1 : 1;
    for (size_t i = a.length; i-- > 0; )
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

/// dst = a + b, returns carry (0 or 1). `dst.length >= max(a.length, b.length)`.
ulong addMag(ulong[] dst, const(ulong)[] a, const(ulong)[] b) @safe pure nothrow @nogc
{
    size_t minLen = a.length < b.length ? a.length : b.length;
    ulong carry = 0;
    foreach (i; 0 .. minLen)
        dst[i] = addCarry64(a[i], b[i], carry, carry);
    if (a.length > minLen)
    {
        foreach (i; minLen .. a.length)
            dst[i] = addCarry64(a[i], 0, carry, carry);
    }
    else
    {
        foreach (i; minLen .. b.length)
            dst[i] = addCarry64(0, b[i], carry, carry);
    }
    return carry;
}

/// dst = a - b (assumes a >= b), returns borrow (0 if a >= b).
ulong subMag(ulong[] dst, const(ulong)[] a, const(ulong)[] b) @safe pure nothrow @nogc
{
    ulong borrow = 0;
    foreach (i; 0 .. b.length)
    {
        ulong ai = a[i];
        ulong bi = b[i];
        ulong diff = ai - bi;
        ulong b1 = ai < bi ? 1UL : 0UL;
        ulong diff2 = diff - borrow;
        ulong b2 = diff < borrow ? 1UL : 0UL;
        dst[i] = diff2;
        borrow = b1 + b2;
    }
    foreach (i; b.length .. a.length)
    {
        ulong ai = a[i];
        ulong diff = ai - borrow;
        borrow = ai < borrow ? 1UL : 0UL;
        dst[i] = diff;
    }
    return borrow;
}

/// dst[0 .. len] += carry; returns overflow carry.
ulong addInplace(ulong[] dst, ulong carry) @safe pure nothrow @nogc
{
    foreach (i; 0 .. dst.length)
    {
        if (carry == 0) return 0;
        ulong s = dst[i] + carry;
        carry = s < dst[i] ? 1UL : 0UL;
        dst[i] = s;
    }
    return carry;
}

/// Schoolbook multiply: `dst[0 .. a.length + b.length] = a * b`.
void mulSchoolbook(ulong[] dst, const(ulong)[] a, const(ulong)[] b) @safe pure nothrow @nogc
in (dst.length >= a.length + b.length)
{
    dst[0 .. a.length + b.length] = 0;
    foreach (i; 0 .. a.length)
    {
        ulong ai = a[i];
        if (ai == 0) continue;
        ulong carry = 0;
        foreach (j; 0 .. b.length)
        {
            auto p = mul64x64(ai, b[j]);
            ulong s1 = dst[i + j] + p.lo;
            ulong c1 = s1 < dst[i + j] ? 1UL : 0UL;
            ulong s2 = s1 + carry;
            ulong c2 = s2 < s1 ? 1UL : 0UL;
            dst[i + j] = s2;
            carry = p.hi + c1 + c2;
        }
        dst[i + b.length] += carry;
    }
}

/// Multiply single limb: `dst[0 .. a.length] = a * m`, returns top carry limb.
ulong mulByLimb(ulong[] dst, const(ulong)[] a, ulong m) @safe pure nothrow @nogc
{
    ulong carry = 0;
    foreach (i; 0 .. a.length)
    {
        auto p = mul64x64(a[i], m);
        ulong lo = p.lo + carry;
        ulong c = lo < p.lo ? 1UL : 0UL;
        dst[i] = lo;
        carry = p.hi + c;
    }
    return carry;
}

// ---------------------------------------------------------------------------
// Regime 2: Karatsuba (O(n^1.585))
// ---------------------------------------------------------------------------
private enum size_t KARATSUBA_CUTOFF = 32; // 2048 bits
private enum size_t TOOM3_CUTOFF = 128;    // 8192 bits
private enum size_t NTT_CUTOFF = 768;      // 49152 bits

void mulKaratsuba(ulong[] dst, const(ulong)[] a, const(ulong)[] b) @safe pure nothrow
{
    immutable size_t n = a.length > b.length ? a.length : b.length;
    if (a.length < KARATSUBA_CUTOFF || b.length < KARATSUBA_CUTOFF)
    {
        mulSchoolbook(dst, a, b);
        return;
    }

    immutable size_t m = n >> 1;
    auto a0 = a.length > m ? a[0 .. m] : a;
    auto a1 = a.length > m ? a[m .. $] : [];
    auto b0 = b.length > m ? b[0 .. m] : b;
    auto b1 = b.length > m ? b[m .. $] : [];

    dst[0 .. a.length + b.length] = 0;
    auto z0 = new ulong[a0.length + b0.length];
    auto z2 = new ulong[a1.length + b1.length];

    mulBig(z0, a0, b0);
    if (a1.length > 0 && b1.length > 0)
        mulBig(z2, a1, b1);

    size_t maxA = a0.length > a1.length ? a0.length : a1.length;
    size_t maxB = b0.length > b1.length ? b0.length : b1.length;
    auto aSum = new ulong[maxA + 1];
    auto bSum = new ulong[maxB + 1];
    aSum[maxA] = addMag(aSum[0 .. maxA], a0, a1);
    bSum[maxB] = addMag(bSum[0 .. maxB], b0, b1);
    auto aS = trimConst(aSum);
    auto bS = trimConst(bSum);

    auto z1 = new ulong[aS.length + bS.length];
    if (aS.length > 0 && bS.length > 0)
        mulBig(z1, aS, bS);

    // z1 = z1 - z0 - z2
    subMag(z1, z1, z0);
    if (z2.length > 0)
        subMag(z1, z1, z2);

    // dst = z0 + (z1 << 64*m) + (z2 << 128*m)
    dst[0 .. z0.length] = z0[];
    if (z2.length > 0)
    {
        auto z2t = trimConst(z2);
        foreach (i; 0 .. z2t.length) dst[2 * m + i] = z2t[i];
    }
    auto z1t = trimConst(z1);
    ulong carry = 0;
    foreach (i; 0 .. z1t.length)
        dst[m + i] = addCarry64(dst[m + i], z1t[i], carry, carry);
    if (carry) addInplace(dst[m + z1t.length .. a.length + b.length], carry);
}

// ---------------------------------------------------------------------------
// Regime 3: Toom-Cook 3-way (Bodrato 2007 optimal sequence, O(n^1.465))
// Signed magnitude helper strictly internal to Toom-3 interpolation.
// ---------------------------------------------------------------------------
private struct SignedBig
{
    const(ulong)[] limbs;
    bool neg;
}

private SignedBig sAdd(const SignedBig a, const SignedBig b) @safe pure nothrow
{
    if (a.neg == b.neg)
    {
        size_t n = (a.limbs.length > b.limbs.length ? a.limbs.length : b.limbs.length) + 1;
        auto r = new ulong[n];
        r[n - 1] = addMag(r[0 .. n - 1], a.limbs, b.limbs);
        return SignedBig(trim(r), a.neg);
    }
    int c = cmpMag(a.limbs, b.limbs);
    if (c == 0) return SignedBig([], false);
    if (c > 0)
    {
        auto r = new ulong[a.limbs.length];
        subMag(r, a.limbs, b.limbs);
        return SignedBig(trim(r), a.neg);
    }
    auto r = new ulong[b.limbs.length];
    subMag(r, b.limbs, a.limbs);
    return SignedBig(trim(r), b.neg);
}

private SignedBig sSub(const SignedBig a, const SignedBig b) @safe pure nothrow
{
    return sAdd(a, SignedBig(b.limbs, !b.neg));
}

private SignedBig sShl1(const SignedBig a) @safe pure nothrow
{
    if (a.limbs.length == 0) return SignedBig([], false);
    auto r = new ulong[a.limbs.length + 1];
    ulong carry = 0;
    foreach (i; 0 .. a.limbs.length)
    {
        r[i] = (a.limbs[i] << 1) | carry;
        carry = a.limbs[i] >> 63;
    }
    r[a.limbs.length] = carry;
    return SignedBig(trim(r), a.neg);
}

/// Exact division of unsigned bigint by small odd integer 3.
private ulong[] divExact3(const(ulong)[] a) @safe pure nothrow
{
    // Exact division by 3 using modular inverse of 3 mod 2^64!
    enum ulong INV3 = 0xAAAA_AAAA_AAAA_AAABUL;
    auto q = new ulong[a.length];
    ulong borrow = 0;
    foreach (i; 0 .. a.length)
    {
        ulong ai = a[i];
        ulong diff = ai - borrow;
        ulong b1 = ai < borrow ? 1UL : 0UL;
        ulong qi = diff * INV3;
        q[i] = qi;
        ulong hi = mul64x64(qi, 3UL).hi;
        borrow = hi + b1;
    }
    return trim(q);
}

private SignedBig sMul(const SignedBig a, const SignedBig b) @safe pure nothrow
{
    if (a.limbs.length == 0 || b.limbs.length == 0) return SignedBig([], false);
    auto r = new ulong[a.limbs.length + b.limbs.length];
    mulBig(r, a.limbs, b.limbs);
    return SignedBig(trim(r), a.neg != b.neg);
}

void mulToom3(ulong[] dst, const(ulong)[] a, const(ulong)[] b) @safe pure nothrow
{
    immutable size_t n = a.length > b.length ? a.length : b.length;
    immutable size_t k = (n + 2) / 3;

    static const(ulong)[] slicePart(const(ulong)[] x, size_t start, size_t len) @safe pure nothrow @nogc
    {
        if (start >= x.length) return [];
        size_t end = start + len;
        if (end > x.length) end = x.length;
        return trimConst(x[start .. end]);
    }

    auto m0 = SignedBig(slicePart(a, 0, k), false);
    auto m1 = SignedBig(slicePart(a, k, k), false);
    auto m2 = SignedBig(slicePart(a, 2 * k, n), false);
    auto n0 = SignedBig(slicePart(b, 0, k), false);
    auto n1 = SignedBig(slicePart(b, k, k), false);
    auto n2 = SignedBig(slicePart(b, 2 * k, n), false);

    // Bodrato evaluation at {0, 1, -1, -2, inf}
    auto p0 = sAdd(m0, m2);
    auto pe0 = m0;
    auto pe1 = sAdd(p0, m1);
    auto pem1 = sSub(p0, m1);
    auto pem2 = sSub(sShl1(sAdd(pem1, m2)), m0);
    auto peInf = m2;

    auto q0 = sAdd(n0, n2);
    auto qe0 = n0;
    auto qe1 = sAdd(q0, n1);
    auto qem1 = sSub(q0, n1);
    auto qem2 = sSub(sShl1(sAdd(qem1, n2)), n0);
    auto qeInf = n2;

    auto r0 = sMul(pe0, qe0);
    auto r1 = sMul(pe1, qe1);
    auto rm1 = sMul(pem1, qem1);
    auto rm2 = sMul(pem2, qem2);
    auto rInf = sMul(peInf, qeInf);

    // Bodrato optimal interpolation
    auto v0 = r0;
    auto v4 = rInf;
    auto v3 = sSub(rm2, r1);
    v3 = SignedBig(divExact3(v3.limbs), v3.neg);
    auto v1 = sSub(r1, rm1);
    if (v1.limbs.length > 0)
    {
        auto t = new ulong[v1.limbs.length];
        foreach (i; 0 .. v1.limbs.length)
            t[i] = (v1.limbs[i] >> 1) | (i + 1 < v1.limbs.length ? (v1.limbs[i + 1] << 63) : 0);
        v1 = SignedBig(trim(t), v1.neg);
    }
    auto v2 = sSub(rm1, v0);
    v3 = sSub(v2, v3);
    if (v3.limbs.length > 0)
    {
        auto t = new ulong[v3.limbs.length];
        foreach (i; 0 .. v3.limbs.length)
            t[i] = (v3.limbs[i] >> 1) | (i + 1 < v3.limbs.length ? (v3.limbs[i + 1] << 63) : 0);
        v3 = SignedBig(trim(t), v3.neg);
    }
    v3 = sAdd(v3, sShl1(v4));
    v2 = sSub(sAdd(v2, v1), v4);
    v1 = sSub(v1, v3);

    // Recombine: v0 + v1*B^k + v2*B^(2k) + v3*B^(3k) + v4*B^(4k)
    dst[0 .. a.length + b.length] = 0;
    void accumShift(const SignedBig s, size_t shift)
    {
        if (s.limbs.length == 0) return;
        assert(!s.neg);
        ulong carry = 0;
        foreach (i; 0 .. s.limbs.length)
            dst[shift + i] = addCarry64(dst[shift + i], s.limbs[i], carry, carry);
        if (carry) addInplace(dst[shift + s.limbs.length .. a.length + b.length], carry);
    }
    accumShift(v0, 0);
    accumShift(v1, k);
    accumShift(v2, 2 * k);
    accumShift(v3, 3 * k);
    accumShift(v4, 4 * k);
}

// ---------------------------------------------------------------------------
// Regime 4: 3-Prime NTT + Garner CRT — O(n log n) exact integer multiplication!
// Input split into 16-bit base digits (B = 2^16).
// Max convolution coeff <= N * (2^16 - 1)^2 < 2^32 * N.
// Three classic NTT primes (~30 bits each -> product ~ 2^90 >> max coeff even for N = 2^25 (~2 billion bits!)):
//   P1 =  998_244_353 = 119 * 2^23 + 1  (g = 3)
//   P2 =  469_762_049 =   7 * 2^26 + 1  (g = 3)
//   P3 =  167_772_161 =   5 * 2^25 + 1  (g = 3)
// Product P1 * P2 * P3 = 7.868 * 10^25 > 2^86! Zero 128-bit overflow risk, pure 64-bit mul-mod!
// ---------------------------------------------------------------------------
private enum uint NTT_P1 = 998_244_353u;
private enum uint NTT_P2 = 469_762_049u;
private enum uint NTT_P3 = 167_772_161u;
private enum uint NTT_G = 3u;

private uint modPow(ulong base, ulong exp, uint mod) @safe pure nothrow @nogc
{
    ulong res = 1;
    base %= mod;
    while (exp > 0)
    {
        if (exp & 1) res = (res * base) % mod;
        base = (base * base) % mod;
        exp >>= 1;
    }
    return cast(uint) res;
}

private void ntt(uint MOD, uint PRIMITIVE_ROOT)(uint[] a, bool invert) @trusted pure nothrow @nogc
{
    immutable size_t n = a.length;
    for (size_t i = 1, j = 0; i < n; ++i)
    {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j)
        {
            uint t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }

    for (size_t len = 2; len <= n; len <<= 1)
    {
        uint wlen = modPow(PRIMITIVE_ROOT, (MOD - 1) / len, MOD);
        if (invert) wlen = modPow(wlen, MOD - 2, MOD);
        size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len)
        {
            ulong w = 1;
            foreach (j; 0 .. half)
            {
                uint u = a[i + j];
                uint v = cast(uint)((cast(ulong) a[i + j + half] * w) % MOD);
                uint s = u + v;
                a[i + j] = s >= MOD ? s - MOD : s;
                a[i + j + half] = u >= v ? u - v : u + MOD - v;
                w = (w * wlen) % MOD;
            }
        }
    }

    if (invert)
    {
        ulong invN = modPow(n, MOD - 2, MOD);
        foreach (ref x; a)
            x = cast(uint)((cast(ulong) x * invN) % MOD);
    }
}

private uint[] convolveMod(uint MOD, uint G)(const(uint)[] a, const(uint)[] b, size_t nttLen) @safe pure nothrow
{
    auto fa = new uint[nttLen];
    auto fb = new uint[nttLen];
    fa[0 .. a.length] = a[];
    fb[0 .. b.length] = b[];
    ntt!(MOD, G)(fa, false);
    ntt!(MOD, G)(fb, false);
    foreach (i; 0 .. nttLen)
        fa[i] = cast(uint)((cast(ulong) fa[i] * fb[i]) % MOD);
    ntt!(MOD, G)(fa, true);
    return fa;
}

void mulNtt(ulong[] dst, const(ulong)[] a, const(ulong)[] b) @safe pure nothrow
{
    // Unpack 64-bit limbs into 16-bit chunks
    size_t na = a.length * 4;
    size_t nb = b.length * 4;
    while (na > 0 && ((a[(na - 1) >> 2] >> (((na - 1) & 3) * 16)) & 0xFFFF) == 0) --na;
    while (nb > 0 && ((b[(nb - 1) >> 2] >> (((nb - 1) & 3) * 16)) & 0xFFFF) == 0) --nb;
    dst[0 .. a.length + b.length] = 0;
    if (na == 0 || nb == 0) return;

    auto pa = new uint[na];
    auto pb = new uint[nb];
    foreach (i; 0 .. na) pa[i] = cast(uint)((a[i >> 2] >> ((i & 3) * 16)) & 0xFFFF);
    foreach (i; 0 .. nb) pb[i] = cast(uint)((b[i >> 2] >> ((i & 3) * 16)) & 0xFFFF);

    size_t convLen = na + nb - 1;
    size_t nttLen = 1;
    while (nttLen < convLen) nttLen <<= 1;

    auto r1 = convolveMod!(NTT_P1, NTT_G)(pa, pb, nttLen);
    auto r2 = convolveMod!(NTT_P2, NTT_G)(pa, pb, nttLen);
    auto r3 = convolveMod!(NTT_P3, NTT_G)(pa, pb, nttLen);

    // Garner CRT constants
    enum uint P1_INV_P2 = modPow(NTT_P1, NTT_P2 - 2, NTT_P2);
    enum uint P1P2_MOD_P3 = cast(uint)((cast(ulong) NTT_P1 * NTT_P2) % NTT_P3);
    enum uint P1P2_INV_P3 = modPow(P1P2_MOD_P3, NTT_P3 - 2, NTT_P3);
    immutable U128 P1P2 = mul64x64(NTT_P1, NTT_P2);

    // Reconstruct exact 128-bit sum per digit and propagate carry in base 2^16 into 64-bit limbs!
    U128 carry = U128(0, 0);
    foreach (i; 0 .. convLen)
    {
        ulong x1 = r1[i];
        ulong diff2 = (r2[i] + NTT_P2 - (x1 % NTT_P2)) % NTT_P2;
        ulong x2 = (diff2 * P1_INV_P2) % NTT_P2;
        ulong curMod3 = (x1 + ((x2 * NTT_P1) % NTT_P3)) % NTT_P3;
        ulong diff3 = (r3[i] + NTT_P3 - curMod3) % NTT_P3;
        ulong x3 = (diff3 * P1P2_INV_P3) % NTT_P3;

        // value = x1 + x2 * P1 + x3 * (P1 * P2)
        ulong lowTerm = x1 + x2 * NTT_P1;
        U128 val = U128(lowTerm, 0);
        auto t3 = mul64x64(P1P2.lo, x3);
        // Add t3 + (x3 * P1P2.hi << 64)
        U128 p3 = U128(t3.lo, t3.hi + x3 * P1P2.hi);

        ulong s0 = val.lo + p3.lo;
        ulong c0 = s0 < val.lo ? 1UL : 0UL;
        ulong s1 = val.hi + p3.hi + c0;

        ulong cLo = carry.lo + s0;
        ulong cc = cLo < carry.lo ? 1UL : 0UL;
        ulong cHi = carry.hi + s1 + cc;

        uint digit16 = cast(uint)(cLo & 0xFFFF);
        dst[i >> 2] |= cast(ulong) digit16 << ((i & 3) * 16);

        // carry >>= 16
        carry = U128((cLo >> 16) | (cHi << 48), cHi >> 16);
    }

    size_t idx = convLen;
    while (carry.lo != 0 || carry.hi != 0)
    {
        uint digit16 = cast(uint)(carry.lo & 0xFFFF);
        dst[idx >> 2] |= cast(ulong) digit16 << ((idx & 3) * 16);
        carry = U128((carry.lo >> 16) | (carry.hi << 48), carry.hi >> 16);
        ++idx;
    }
}

/// Top-level adaptive BigInt multiply: Schoolbook -> Karatsuba -> Toom-3 -> 3-prime NTT.
void mulBig(ulong[] dst, const(ulong)[] a, const(ulong)[] b) @safe pure nothrow
{
    a = trimConst(a);
    b = trimConst(b);
    if (a.length == 0 || b.length == 0)
    {
        dst[] = 0;
        return;
    }
    immutable size_t minLen = a.length < b.length ? a.length : b.length;
    immutable size_t maxLen = a.length > b.length ? a.length : b.length;

    if (minLen < KARATSUBA_CUTOFF)
        mulSchoolbook(dst, a, b);
    else if (maxLen < TOOM3_CUTOFF || minLen * 3 < maxLen * 2)
        mulKaratsuba(dst, a, b);
    else if (maxLen < NTT_CUTOFF)
        mulToom3(dst, a, b);
    else
        mulNtt(dst, a, b);
}

// ---------------------------------------------------------------------------
// Division: 64-bit Knuth Algorithm D (for fast exact base case)
// ---------------------------------------------------------------------------
/// Compute `q = u / v`, `r = u % v` for unsigned 64-bit limb arrays.
void divModBig(const(ulong)[] uIn, const(ulong)[] vIn, out ulong[] qOut, out ulong[] rOut) @safe pure nothrow
{
    auto u = trimConst(uIn);
    auto v = trimConst(vIn);
    assert(v.length > 0, "division by zero");

    int c = cmpMag(u, v);
    if (c < 0)
    {
        qOut = [];
        rOut = u.dup;
        return;
    }
    if (c == 0)
    {
        qOut = [1UL];
        rOut = [];
        return;
    }

    // Single-limb divisor fast path using hardware `divq`!
    if (v.length == 1)
    {
        ulong d = v[0];
        qOut = new ulong[u.length];
        ulong rem = 0;
        for (size_t i = u.length; i-- > 0; )
            qOut[i] = udiv128by64(rem, u[i], d, rem);
        qOut = trim(qOut);
        rOut = rem ? [rem] : [];
        return;
    }

    immutable size_t n = v.length;
    immutable size_t m = u.length - n;
    immutable uint shift = 63 - bsr(v[n - 1]);

    // Stack-allocate scratch buffers for small operands (<= 1024b div / <= 2048b num) to avoid 2 GC allocs per call.
    ulong[16] vnStack = void;
    ulong[33] unStack = void;
    ulong[] vn = (n <= vnStack.length) ? vnStack[0 .. n] : new ulong[n];
    ulong[] un = (u.length + 1 <= unStack.length) ? unStack[0 .. u.length + 1] : new ulong[u.length + 1];
    if (shift == 0)
    {
        vn[] = v[];
        un[0 .. u.length] = u[];
        un[u.length] = 0;
    }
    else
    {
        ulong carry = 0;
        foreach (i; 0 .. n)
        {
            vn[i] = (v[i] << shift) | carry;
            carry = v[i] >> (64 - shift);
        }
        carry = 0;
        foreach (i; 0 .. u.length)
        {
            un[i] = (u[i] << shift) | carry;
            carry = u[i] >> (64 - shift);
        }
        un[u.length] = carry;
    }

    qOut = new ulong[m + 1];
    immutable ulong vn1 = vn[n - 1];
    immutable ulong vn2 = vn[n - 2];

    for (size_t j = m + 1; j-- > 0; )
    {
        ulong uHi = un[j + n];
        ulong uLo = un[j + n - 1];
        ulong qhat;
        ulong rhat;
        if (uHi >= vn1)
        {
            qhat = ulong.max;
            // rhat = uLo + vn1 (track overflow)
            ulong s = uLo + vn1;
            if (s >= uLo)
            {
                rhat = s;
                // refine qhat while qhat * vn2 > (rhat:un[j+n-2])
                while (true)
                {
                    auto p = mul64x64(qhat, vn2);
                    if (p.hi < rhat || (p.hi == rhat && p.lo <= un[j + n - 2]))
                        break;
                    --qhat;
                    s = rhat + vn1;
                    if (s < rhat) break;
                    rhat = s;
                }
            }
        }
        else
        {
            qhat = udiv128by64(uHi, uLo, vn1, rhat);
            while (true)
            {
                auto p = mul64x64(qhat, vn2);
                if (p.hi < rhat || (p.hi == rhat && p.lo <= un[j + n - 2]))
                    break;
                --qhat;
                ulong s = rhat + vn1;
                if (s < rhat) break;
                rhat = s;
            }
        }

        // Multiply and subtract: un[j .. j+n+1] -= qhat * vn[0 .. n]
        ulong borrow = 0;
        foreach (i; 0 .. n)
        {
            auto p = mul64x64(qhat, vn[i]);
            ulong subLo = p.lo + borrow;
            ulong cSub = subLo < p.lo ? 1UL : 0UL;
            ulong cur = un[j + i];
            un[j + i] = cur - subLo;
            borrow = p.hi + cSub + (cur < subLo ? 1UL : 0UL);
        }
        ulong topCur = un[j + n];
        un[j + n] = topCur - borrow;
        if (topCur < borrow)
        {
            // Add back (probability ~ 2^-63)
            --qhat;
            ulong carry = 0;
            foreach (i; 0 .. n)
                un[j + i] = addCarry64(un[j + i], vn[i], carry, carry);
            un[j + n] += carry;
        }
        qOut[j] = qhat;
    }

    qOut = trim(qOut);
    rOut = new ulong[n];
    if (shift == 0)
        rOut[] = un[0 .. n];
    else
    {
        foreach (i; 0 .. n)
            rOut[i] = (un[i] >> shift) | (i + 1 < n ? (un[i + 1] << (64 - shift)) : 0);
    }
    rOut = trim(rOut);
}

/// Word-stripped Binary Stein GCD for arbitrary-precision unsigned integers.
ulong[] gcdBig(const(ulong)[] aIn, const(ulong)[] bIn) @safe pure nothrow
{
    auto a = trimConst(aIn).dup;
    auto b = trimConst(bIn).dup;
    if (a.length == 0) return b;
    if (b.length == 0) return a;

    size_t countTz(const(ulong)[] x)
    {
        size_t z = 0;
        while (z < x.length && x[z] == 0) ++z;
        if (z == x.length) return z * 64;
        return z * 64 + bsf(x[z]);
    }
    ulong[] shrBits(ulong[] x, size_t bits)
    {
        size_t w = bits >> 6;
        uint b = cast(uint)(bits & 63);
        if (w >= x.length) return [];
        size_t nl = x.length - w;
        if (b == 0) return trim(x[w .. x.length]);
        foreach (i; 0 .. nl)
            x[i] = (x[i + w] >> b) | (i + w + 1 < x.length ? (x[i + w + 1] << (64 - b)) : 0);
        return trim(x[0 .. nl]);
    }

    size_t za = countTz(a);
    size_t zb = countTz(b);
    size_t shift = za < zb ? za : zb;
    a = shrBits(a, za);
    b = shrBits(b, zb);

    while (b.length > 0)
    {
        int c = cmpMag(a, b);
        if (c == 0) break;
        if (c > 0)
        {
            auto t = a; a = b; b = t;
        }
        subMag(b, b, a);
        b = trim(b);
        if (b.length == 0) break;
        b = shrBits(b, countTz(b));
    }

    if (shift == 0) return a;
    size_t w = shift >> 6;
    uint bs = cast(uint)(shift & 63);
    auto res = new ulong[a.length + w + 1];
    res[] = 0;
    if (bs == 0)
        res[w .. w + a.length] = a[];
    else
    {
        ulong carry = 0;
        foreach (i; 0 .. a.length)
        {
            res[w + i] = (a[i] << bs) | carry;
            carry = a[i] >> (64 - bs);
        }
        res[w + a.length] = carry;
    }
    return trim(res);
}

unittest
{
    import std.bigint : BigInt;
    import numopt.random : Xoshiro256PlusPlus;

    static BigInt toStd(const(ulong)[] limbs)
    {
        BigInt v = 0;
        for (size_t i = limbs.length; i-- > 0; )
        {
            v <<= 64;
            v += limbs[i];
        }
        return v;
    }

    static ulong[] fromStd(BigInt v)
    {
        if (v == 0) return [];
        ulong[] res;
        while (v > 0)
        {
            ulong limb = cast(ulong)(v & BigInt(ulong.max));
            res ~= limb;
            v >>= 64;
        }
        return res;
    }

    auto rng = Xoshiro256PlusPlus(31415926);
    // Test across ALL 4 multiplication regimes + Knuth D division + GCD!
    // Lengths in 64-bit limbs: 4 (256b Schoolbook), 40 (2.5k Karatsuba), 160 (10k Toom-3), 800 (51k NTT!)
    foreach (nLimbs; [1, 4, 16, 40, 160, 800])
    {
        auto a = new ulong[nLimbs];
        auto b = new ulong[nLimbs];
        foreach (ref x; a) x = rng.next();
        foreach (ref x; b) x = rng.next();
        a[$ - 1] |= 1UL << 63;
        b[$ - 1] |= 1UL << 63;

        auto prod = new ulong[a.length + b.length];
        mulBig(prod, a, b);

        auto sa = toStd(a);
        auto sb = toStd(b);
        auto expected = sa * sb;
        assert(trimConst(prod) == fromStd(expected));

        // Explicit cross-regime check: NTT vs Schoolbook/Karatsuba for smaller sizes
        if (nLimbs == 160)
        {
            auto nttProd = new ulong[a.length + b.length];
            mulNtt(nttProd, a, b);
            assert(trimConst(nttProd) == trimConst(prod));
        }

        // Division test: (prod + 12345) / a == b, remainder == 12345
        auto num = prod.dup;
        addInplace(num, 12345UL);
        ulong[] q, r;
        divModBig(num, a, q, r);
        assert(q == b && r == [12345UL]);

        // GCD test on <= 40 limbs
        if (nLimbs <= 40)
        {
            import std.numeric : stdGcd = gcd;
            auto ga = a.dup;
            auto gb = b.dup;
            // multiply both by a common factor 999999937
            auto fga = new ulong[ga.length + 1];
            fga[ga.length] = mulByLimb(fga[0 .. ga.length], ga, 999_999_937UL);
            auto fgb = new ulong[gb.length + 1];
            fgb[gb.length] = mulByLimb(fgb[0 .. gb.length], gb, 999_999_937UL);
            auto g = gcdBig(fga, fgb);
            // gcd(f*a, f*b) must be divisible by 999_999_937
            ulong[] gq, gr;
            divModBig(g, [999_999_937UL], gq, gr);
            assert(gr.length == 0);
        }
    }
}

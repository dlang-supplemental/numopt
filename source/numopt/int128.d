/**
 * High-speed 128-bit unsigned arithmetic & runtime constant-divisor fast division.
 *
 * Replaces core.int128's 10x 32-bit partial-product mul with 3x 64-bit mulq
 * and adds Granlund-Montgomery + Lemire (2019) direct-remainder / exact-divisibility helpers.
 */
module numopt.int128;

version (LDC) version (X86_64)
{
    private ulong udiv128by64SideEffect(ulong hi, ulong lo, ulong d, out ulong rem) @trusted nothrow @nogc
    {
        ulong q = void;
        ulong r = void;
        // Not marked `pure` so LLVM emits `sideeffect` and will not hoist trapping
        // `divq` above a caller's `if (d != 0 && hi < d)` guard under -release.
        asm nothrow @nogc
        {
            "divq %4"
            : "=a"(q), "=d"(r)
            : "a"(lo), "d"(hi), "r"(d)
            : "cc";
        }
        rem = r;
        return q;
    }
}

@safe pure nothrow @nogc:

struct U128
{
    ulong lo;
    ulong hi;

    @safe pure nothrow @nogc:

    pragma(inline, true)
    bool opEquals(const U128 rhs) const
    {
        return lo == rhs.lo && hi == rhs.hi;
    }

    pragma(inline, true)
    int opCmp(const U128 rhs) const
    {
        if (hi != rhs.hi) return hi < rhs.hi ? -1 : 1;
        if (lo != rhs.lo) return lo < rhs.lo ? -1 : 1;
        return 0;
    }
}

/// Exact 64x64 -> 128-bit unsigned multiply (single `mulq` on x86-64).
pragma(inline, true)
U128 mul64x64(ulong a, ulong b)
{
    if (!__ctfe)
    {
        version (LDC)
        {
            static if (is(__vector(ulong[2])))
            {
                // Single pure LLVM IR i128 multiply returning <2 x i64> (SSA registers,
                // no struct-name mangling): emits one mulq/mulx with full constant-folding,
                // LICM, and scheduling, avoiding both LDC inline-asm -O1/-O2 bugs and double calls.
                // Guarded by `is(__vector(ulong[2]))` (LDC does not define D_SIMD on x86-64).
                // @trusted: pure arithmetic with no memory access, traps, or poison escape.
                import ldc.llvmasm : __ir_pure;
                alias U64x2 = __vector(ulong[2]);
                immutable U64x2 r = (() @trusted => __ir_pure!(`
                    %a = zext i64 %0 to i128
                    %b = zext i64 %1 to i128
                    %p = mul i128 %a, %b
                    %lo = trunc i128 %p to i64
                    %sh = lshr i128 %p, 64
                    %hi = trunc i128 %sh to i64
                    %v0 = insertelement <2 x i64> poison, i64 %lo, i32 0
                    %v1 = insertelement <2 x i64> %v0, i64 %hi, i32 1
                    ret <2 x i64> %v1
                `, U64x2)(a, b))();
                return U128(r.array[0], r.array[1]);
            }
        }
        else version (D_InlineAsm_X86_64)
        {
            ulong lo = void;
            ulong hi = void;
            asm pure nothrow @nogc @trusted
            {
                mov RAX, a;
                mul b;
                mov lo, RAX;
                mov hi, RDX;
            }
            return U128(lo, hi);
        }
    }

    // Portable 32-bit split fallback (CTFE / non-x86_64 DMD)
    immutable ulong a0 = a & 0xFFFF_FFFFUL;
    immutable ulong a1 = a >> 32;
    immutable ulong b0 = b & 0xFFFF_FFFFUL;
    immutable ulong b1 = b >> 32;

    immutable ulong p00 = a0 * b0;
    immutable ulong p01 = a0 * b1;
    immutable ulong p10 = a1 * b0;
    immutable ulong p11 = a1 * b1;

    immutable ulong mid = (p00 >> 32) + (p01 & 0xFFFF_FFFFUL) + (p10 & 0xFFFF_FFFFUL);
    immutable ulong lo = (p00 & 0xFFFF_FFFFUL) | (mid << 32);
    immutable ulong hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return U128(lo, hi);
}

/// High 64 bits of 64x64 unsigned product.
pragma(inline, true)
ulong mulHigh64(ulong a, ulong b)
{
    return mul64x64(a, b).hi;
}

/// 128x128 -> low 128-bit unsigned multiply using 3x 64-bit multiplies (vs 10x 32-bit in core.int128).
pragma(inline, true)
U128 mul128(U128 a, U128 b)
{
    auto p = mul64x64(a.lo, b.lo);
    p.hi += a.lo * b.hi + a.hi * b.lo;
    return p;
}

/// 128-bit add with wrapping.
pragma(inline, true)
U128 add128(U128 a, U128 b)
{
    immutable ulong lo = a.lo + b.lo;
    immutable ulong carry = lo < a.lo ? 1UL : 0UL;
    return U128(lo, a.hi + b.hi + carry);
}

/// 128-bit add with explicit carry-in/carry-out (for bigint limbs).
pragma(inline, true)
ulong addCarry64(ulong a, ulong b, ulong cin, out ulong cout)
{
    immutable ulong s1 = a + b;
    immutable ulong c1 = s1 < a ? 1UL : 0UL;
    immutable ulong s2 = s1 + cin;
    immutable ulong c2 = s2 < s1 ? 1UL : 0UL;
    cout = c1 + c2;
    return s2;
}

/// 128-bit subtract (direct borrow, avoiding core.int128's add(a, neg(b))).
pragma(inline, true)
U128 sub128(U128 a, U128 b)
{
    immutable ulong lo = a.lo - b.lo;
    immutable ulong borrow = a.lo < b.lo ? 1UL : 0UL;
    return U128(lo, a.hi - b.hi - borrow);
}

/// 128-bit shift left (0 <= s < 128).
pragma(inline, true)
U128 shl128(U128 a, uint s)
{
    assert(s < 128);
    if (s == 0) return a;
    if (s >= 64) return U128(0, a.lo << (s - 64));
    return U128(a.lo << s, (a.hi << s) | (a.lo >> (64 - s)));
}

/// 128-bit logical shift right (0 <= s < 128).
pragma(inline, true)
U128 shr128(U128 a, uint s)
{
    assert(s < 128);
    if (s == 0) return a;
    if (s >= 64) return U128(a.hi >> (s - 64), 0);
    return U128((a.lo >> s) | (a.hi << (64 - s)), a.hi >> s);
}

/// Divide 128-bit `(hi:lo)` by 64-bit `d`, requiring `hi < d` so quotient fits in 64 bits.
pragma(inline, true)
ulong udiv128by64(ulong hi, ulong lo, ulong d, out ulong rem)
{
    assert(d != 0 && hi < d);
    if (!__ctfe)
    {
        version (LDC)
        {
            version (X86_64)
            {
                alias PureDivFn = ulong function(ulong, ulong, ulong, out ulong) @trusted pure nothrow @nogc;
                return (() @trusted => (cast(PureDivFn) &udiv128by64SideEffect)(hi, lo, d, rem))();
            }
        }
        else version (D_InlineAsm_X86_64)
        {
            ulong q = void;
            ulong r = void;
            asm pure nothrow @nogc @trusted
            {
                mov RDX, hi;
                mov RAX, lo;
                div d;
                mov q, RAX;
                mov r, RDX;
            }
            rem = r;
            return q;
        }
    }

    // Portable Knuth Algorithm D specialized for 2x1 32-bit half-words.
    import core.bitop : bsr;
    immutable uint s = 63 - bsr(d);
    immutable ulong vn = d << s;
    immutable ulong vn1 = vn >> 32;
    immutable ulong vn0 = vn & 0xFFFF_FFFFUL;

    immutable ulong un32 = s == 0 ? hi : ((hi << s) | (lo >> (64 - s)));
    immutable ulong un10 = lo << s;
    immutable ulong un1 = un10 >> 32;
    immutable ulong un0 = un10 & 0xFFFF_FFFFUL;

    enum ulong B = 1UL << 32;
    ulong q1 = un32 / vn1;
    ulong rhat = un32 - q1 * vn1;
    while (q1 >= B || q1 * vn0 > B * rhat + un1)
    {
        --q1;
        rhat += vn1;
        if (rhat >= B) break;
    }

    immutable ulong un21 = un32 * B + un1 - q1 * vn;
    ulong q0 = un21 / vn1;
    rhat = un21 - q0 * vn1;
    while (q0 >= B || q0 * vn0 > B * rhat + un0)
    {
        --q0;
        rhat += vn1;
        if (rhat >= B) break;
    }

    rem = (un21 * B + un0 - q0 * vn) >> s;
    return q1 * B + q0;
}

/// Runtime fast unsigned 32-bit division & modulo (Granlund-Montgomery + Lemire direct remainder).
struct FastDivU32
{
    uint d;
    ulong magic;    // Lemire reciprocal ceil(2^64 / d) for direct mul-shift div/mod
    uint modInv;    // modular inverse of odd part mod 2^32 (for exact divisibility)
    uint tz;        // trailing zeros of d
    uint maxQ;      // uint.max / divisor

    pure nothrow @nogc this(uint divisor)
    in (divisor > 0)
    {
        import core.bitop : bsf;
        d = divisor;
        tz = bsf(divisor);
        immutable uint dOdd = divisor >> tz;
        // Odd dOdd satisfies dOdd^2 == 1 (mod 8) -> 3 bits; 4 Newton-Raphson steps: 3->6->12->24->48 >= 32.
        uint inv = dOdd;
        inv *= 2 - dOdd * inv;
        inv *= 2 - dOdd * inv;
        inv *= 2 - dOdd * inv;
        inv *= 2 - dOdd * inv;
        modInv = inv;
        maxQ = uint.max / divisor;
        // Lemire 64-bit reciprocal: ceil(2^64 / d) = floor((2^64 - 1) / d) + 1
        magic = ulong.max / divisor + 1;
    }

    /// Quotient `n / d` for any uint `n`.
    pragma(inline, true)
    uint div(uint n) const @safe pure nothrow @nogc
    {
        if (d == 1) return n;
        // When d is power of 2, shift suffices
        if ((d & (d - 1)) == 0) return n >> tz;
        return cast(uint) mulHigh64(magic, n);
    }

    /// Direct remainder `n % d` without computing quotient (Lemire-Kaser-Kurz 2019).
    pragma(inline, true)
    uint mod(uint n) const @safe pure nothrow @nogc
    {
        if (d == 1) return 0;
        if ((d & (d - 1)) == 0) return n & (d - 1);
        immutable ulong lowbits = magic * n;
        return cast(uint) mulHigh64(lowbits, d);
    }

    /// Exact divisibility test `(n % d) == 0` in 1 multiply + 1 rotate + 1 compare!
    pragma(inline, true)
    bool isDivisible(uint n) const @safe pure nothrow @nogc
    {
        import core.bitop : ror;
        return ror(n * modInv, tz) <= maxQ;
    }
}

/// Fast exact divisibility & quotient for runtime 64-bit unsigned divisor.
struct FastDivU64
{
    ulong d;
    ulong modInv;
    uint tz;
    ulong maxQ;

    pure nothrow @nogc this(ulong divisor)
    in (divisor > 0)
    {
        import core.bitop : bsf;
        d = divisor;
        tz = bsf(divisor);
        immutable ulong dOdd = divisor >> tz;
        // Odd dOdd satisfies dOdd^2 == 1 (mod 8) -> 3 bits; 5 Newton-Raphson steps: 3->6->12->24->48->96 >= 64.
        ulong inv = dOdd;
        inv *= 2 - dOdd * inv;
        inv *= 2 - dOdd * inv;
        inv *= 2 - dOdd * inv;
        inv *= 2 - dOdd * inv;
        inv *= 2 - dOdd * inv;
        modInv = inv;
        maxQ = ulong.max / divisor;
    }

    pragma(inline, true)
    bool isDivisible(ulong n) const @safe pure nothrow @nogc
    {
        import core.bitop : ror;
        return ror(n * modInv, tz) <= maxQ;
    }
}

/// Compile-time exact divisibility helper for constant unsigned divisor `D`.
pragma(inline, true)
bool isDivisibleBy(ulong D)(ulong n)
if (D > 0)
{
    import core.bitop : bsf, ror;
    enum uint tz = bsf(D);
    enum ulong dOdd = D >> tz;
    enum ulong inv = {
        ulong x = dOdd;
        static foreach (_; 0 .. 5) x *= 2 - dOdd * x;
        return x;
    }();
    enum ulong maxQ = ulong.max / D;
    return ror(n * inv, tz) <= maxQ;
}

unittest
{
    import core.int128 : Cent, mul, udivmod;
    static Cent makeCent(ulong lo, ulong hi) @safe pure nothrow @nogc
    {
        Cent c;
        c.lo = lo;
        c.hi = hi;
        return c;
    }

    // Differential test mul64x64 & mul128 against core.int128
    ulong[6] edges = [0UL, 1UL, 2UL, 0xFFFF_FFFFUL, 0x8000_0000_0000_0000UL, ulong.max];
    foreach (a; edges)
        foreach (b; edges)
        {
            auto r = mul64x64(a, b);
            auto refR = mul(a, b);
            assert(r.lo == refR.lo && r.hi == refR.hi);
        }

    // Randomized 50k pairs
    ulong s = 0xDEADBEEFCAFEBABEUL;
    ulong next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    foreach (_; 0 .. 50_000)
    {
        ulong a = next(), b = next(), c = next(), d = next();
        auto p64 = mul64x64(a, b);
        auto r64 = mul(a, b);
        assert(p64.lo == r64.lo && p64.hi == r64.hi);

        auto p128 = mul128(U128(a, b), U128(c, d));
        auto r128 = mul(makeCent(a, b), makeCent(c, d));
        assert(p128.lo == r128.lo && p128.hi == r128.hi);

        if (d > b)
        {
            ulong rem;
            ulong q = udiv128by64(b, a, d, rem);
            Cent refRem;
            Cent refQ = udivmod(makeCent(a, b), makeCent(d, 0), refRem);
            assert(q == refQ.lo && refQ.hi == 0 && rem == refRem.lo && refRem.hi == 0);
        }
    }

    // CTFE check
    enum ctfeP = mul64x64(ulong.max, ulong.max);
    static assert(ctfeP.lo == 1 && ctfeP.hi == ulong.max - 1);

    // FastDivU32 / FastDivU64 / isDivisibleBy
    foreach (uint div; [1u, 2u, 3u, 5u, 6u, 7u, 10u, 12u, 13u, 100u, 997u, 65536u, 0xFFFF_FFFFu])
    {
        auto fd = FastDivU32(div);
        auto fd64 = FastDivU64(div);
        foreach (uint n; [0u, 1u, div - 1, div, div + 1, div * 2, 0x7FFF_FFFFu, uint.max])
        {
            assert(fd.div(n) == n / div);
            assert(fd.mod(n) == n % div);
            assert(fd.isDivisible(n) == (n % div == 0));
            assert(fd64.isDivisible(n) == (n % div == 0));
        }
        foreach (_; 0 .. 500)
        {
            uint n = cast(uint) next();
            assert(fd.div(n) == n / div);
            assert(fd.mod(n) == n % div);
            assert(fd.isDivisible(n) == (n % div == 0));
        }
    }

    assert(isDivisibleBy!7(0) && isDivisibleBy!7(49) && !isDivisibleBy!7(50));
    assert(isDivisibleBy!12(144) && !isDivisibleBy!12(145));
    assert(isDivisibleBy!10(ulong.max - 5) && !isDivisibleBy!10(ulong.max));
}

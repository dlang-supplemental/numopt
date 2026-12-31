/**
 * Fast CRC32 (Slicing-by-16 + hardware SSE4.2 CRC32C),
 * fast SWAR/SIMD UTF-8 validator (Keiser-Lemire / simdutf inspired),
 * and branchless Binary Stein GCD using hardware bsf/tzcnt.
 */
module numopt.crc_utf;

import core.bitop : bsf;

// IEEE 802.3 CRC32 (polynomial 0xEDB88320 reflected) slicing-by-16 tables (CTFE-generated)
private static immutable uint[256][16] CRC32_IEEE_TABLES = () {
    uint[256][16] t;
    enum uint POLY = 0xEDB8_8320u;
    foreach (i; 0 .. 256)
    {
        uint c = cast(uint) i;
        foreach (_; 0 .. 8)
            c = (c & 1) ? ((c >> 1) ^ POLY) : (c >> 1);
        t[0][i] = c;
    }
    foreach (s; 1 .. 16)
        foreach (i; 0 .. 256)
            t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFF];
    return t;
}();

/// Slicing-by-16 IEEE CRC32 (2x fewer loop iterations than Phobos's slicing-by-8).
uint crc32Ieee(scope const(ubyte)[] data, uint seed = 0) @trusted pure nothrow @nogc
{
    uint crc = ~seed;
    const(ubyte)* p = data.ptr;
    size_t len = data.length;

    if (!__ctfe)
    {
        while (len >= 16)
        {
            uint w0 = *cast(const(uint)*) p ^ crc;
            uint w1 = *cast(const(uint)*)(p + 4);
            uint w2 = *cast(const(uint)*)(p + 8);
            uint w3 = *cast(const(uint)*)(p + 12);

            crc = CRC32_IEEE_TABLES[15][w0 & 0xFF]
                ^ CRC32_IEEE_TABLES[14][(w0 >> 8) & 0xFF]
                ^ CRC32_IEEE_TABLES[13][(w0 >> 16) & 0xFF]
                ^ CRC32_IEEE_TABLES[12][w0 >> 24]
                ^ CRC32_IEEE_TABLES[11][w1 & 0xFF]
                ^ CRC32_IEEE_TABLES[10][(w1 >> 8) & 0xFF]
                ^ CRC32_IEEE_TABLES[9][(w1 >> 16) & 0xFF]
                ^ CRC32_IEEE_TABLES[8][w1 >> 24]
                ^ CRC32_IEEE_TABLES[7][w2 & 0xFF]
                ^ CRC32_IEEE_TABLES[6][(w2 >> 8) & 0xFF]
                ^ CRC32_IEEE_TABLES[5][(w2 >> 16) & 0xFF]
                ^ CRC32_IEEE_TABLES[4][w2 >> 24]
                ^ CRC32_IEEE_TABLES[3][w3 & 0xFF]
                ^ CRC32_IEEE_TABLES[2][(w3 >> 8) & 0xFF]
                ^ CRC32_IEEE_TABLES[1][(w3 >> 16) & 0xFF]
                ^ CRC32_IEEE_TABLES[0][w3 >> 24];
            p += 16;
            len -= 16;
        }
    }

    foreach (i; 0 .. len)
        crc = (crc >> 8) ^ CRC32_IEEE_TABLES[0][(crc ^ p[i]) & 0xFF];
    return ~crc;
}

// Castagnoli CRC32C (polynomial 0x82F63B78 reflected) slicing-by-8 fallback table
private static immutable uint[256][8] CRC32C_TABLES = () {
    uint[256][8] t;
    enum uint POLY = 0x82F6_3B78u;
    foreach (i; 0 .. 256)
    {
        uint c = cast(uint) i;
        foreach (_; 0 .. 8)
            c = (c & 1) ? ((c >> 1) ^ POLY) : (c >> 1);
        t[0][i] = c;
    }
    foreach (s; 1 .. 8)
        foreach (i; 0 .. 256)
            t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFF];
    return t;
}();

// Precomputed GF(2) shift tables for 3-way parallel CRC32C (CHUNK = 256 bytes per lane).
// For reflected CRC32C, advancing raw state `x` through `N` zero bytes equals linear map M^N * x.
private uint[32] gf2MatrixSquare(const ref uint[32] mat) @safe pure nothrow @nogc
{
    uint[32] outM;
    foreach (n; 0 .. 32)
    {
        uint v = mat[n];
        uint sum = 0;
        uint bit = 0;
        while (v != 0)
        {
            if (v & 1) sum ^= mat[bit];
            v >>= 1;
            ++bit;
        }
        outM[n] = sum;
    }
    return outM;
}

private uint[32] crc32cZeroMatrix(size_t nBytes) @safe pure nothrow @nogc
{
    enum uint POLY = 0x82F6_3B78u;
    uint[32] odd;
    odd[0] = POLY;
    uint row = 1;
    foreach (n; 1 .. 32) { odd[n] = row; row <<= 1; }
    // One byte = 8 zero bits (square 3 times).
    uint[32] sq = gf2MatrixSquare(odd);
    sq = gf2MatrixSquare(sq);
    sq = gf2MatrixSquare(sq);
    // Start with identity matrix; binary-exponentiate by nBytes.
    uint[32] acc;
    foreach (n; 0 .. 32) acc[n] = 1u << n;
    while (nBytes > 0)
    {
        if (nBytes & 1)
        {
            uint[32] next;
            foreach (n; 0 .. 32)
            {
                uint v = acc[n];
                uint sum = 0;
                uint bit = 0;
                while (v != 0)
                {
                    if (v & 1) sum ^= sq[bit];
                    v >>= 1;
                    ++bit;
                }
                next[n] = sum;
            }
            acc = next;
        }
        sq = gf2MatrixSquare(sq);
        nBytes >>= 1;
    }
    return acc;
}

private uint[256][4] buildShiftTable(size_t nBytes) @safe pure nothrow @nogc
{
    immutable mat = crc32cZeroMatrix(nBytes);
    uint[256][4] tbl;
    foreach (b; 0 .. 4)
        foreach (v; 0 .. 256)
        {
            uint sum = 0;
            foreach (bit; 0 .. 8)
                if (v & (1u << bit))
                    sum ^= mat[b * 8 + bit];
            tbl[b][v] = sum;
        }
    return tbl;
}

private enum size_t CRC32C_LANE_BYTES = 256;
private static immutable uint[256][4] CRC32C_SHIFT_256 = buildShiftTable(CRC32C_LANE_BYTES);
private static immutable uint[256][4] CRC32C_SHIFT_512 = buildShiftTable(CRC32C_LANE_BYTES * 2);

pragma(inline, true)
private uint crc32cApplyShift(const ref uint[256][4] tbl, uint x) @safe pure nothrow @nogc
{
    return tbl[0][x & 0xFF]
         ^ tbl[1][(x >> 8) & 0xFF]
         ^ tbl[2][(x >> 16) & 0xFF]
         ^ tbl[3][x >> 24];
}

version (LDC) version (X86_64)
{
    import ldc.attributes : target;

    // LDC 1.42 stamps the module's default target-features ("+cx16") onto
    // @llvm.x86.sse42.crc32.* declarations/call sites even inside @target("sse4.2"),
    // crashing SelectionDAG under default (non-native) targets. Use direct 1-insn
    // crc32q/crc32b asm here so runtime-dispatched HW CRC32C compiles on every target.
    // 3-way parallel striping (3 x 256 B) breaks Zen 3's 3-cycle crc32q latency chain.
    @target("sse4.2")
    private uint crc32cHwSse42(uint crc, const(ubyte)* p, size_t len) @trusted pure nothrow @nogc
    {
        pragma(inline, true)
        static ulong crcStep64(ulong c, ulong v) @trusted pure nothrow @nogc
        {
            asm pure nothrow @nogc
            {
                "crc32q %2, %0"
                : "=r"(c)
                : "0"(c), "r"(v);
            }
            return c;
        }

        static ulong loadU64(const(ubyte)* ptr) @trusted pure nothrow @nogc
        {
            import core.stdc.string : memcpy;
            ulong v = void;
            memcpy(&v, ptr, 8);
            return v;
        }

        enum size_t STRIPE = CRC32C_LANE_BYTES * 3; // 768 B
        enum size_t LANE_U64 = CRC32C_LANE_BYTES / 8; // 32 ulongs
        while (len >= STRIPE)
        {
            const(ubyte)* p0 = p;
            const(ubyte)* p1 = p + CRC32C_LANE_BYTES;
            const(ubyte)* p2 = p + CRC32C_LANE_BYTES * 2;
            ulong c0 = crc;
            ulong c1 = 0;
            ulong c2 = 0;
            foreach (k; 0 .. LANE_U64)
            {
                c0 = crcStep64(c0, loadU64(p0 + k * 8));
                c1 = crcStep64(c1, loadU64(p1 + k * 8));
                c2 = crcStep64(c2, loadU64(p2 + k * 8));
            }
            crc = crc32cApplyShift(CRC32C_SHIFT_512, cast(uint) c0)
                ^ crc32cApplyShift(CRC32C_SHIFT_256, cast(uint) c1)
                ^ cast(uint) c2;
            p += STRIPE;
            len -= STRIPE;
        }

        ulong c64 = crc;
        while (len >= 8)
        {
            c64 = crcStep64(c64, loadU64(p));
            p += 8;
            len -= 8;
        }
        crc = cast(uint) c64;
        while (len > 0)
        {
            ubyte b = *p++;
            asm pure nothrow @nogc
            {
                "crc32b %2, %0"
                : "=r"(crc)
                : "0"(crc), "r"(b);
            }
            --len;
        }
        return ~crc;
    }

    // Direct vmovdqu + vpmovmskb avoids LDC 1.42's @target intrinsic feature-stamp bug.
    // Typed 32-byte "m" input expresses the exact memory read so LLVM cannot hoist or
    // reorder stores across this pure asm; LLVM's X86 VZeroUpper pass emits vzeroupper
    // automatically on exit from this non-inlined AVX2 function when needed.
    @target("avx2")
    pragma(inline, false)
    private size_t skipAsciiAvx2(const(ubyte)* p, size_t n) @trusted pure nothrow @nogc
    {
        size_t i = 0;
        while (i + 32 <= n)
        {
            uint mask = void;
            const(ubyte[32])* chunk = cast(const(ubyte[32])*) (p + i);
            asm pure nothrow @nogc
            {
                "vmovdqu %1, %%ymm0\n\tvpmovmskb %%ymm0, %0"
                : "=r"(mask)
                : "m"(*chunk)
                : "ymm0";
            }
            if (mask != 0)
                break;
            i += 32;
        }
        return i;
    }
}

/// Castagnoli CRC32C using hardware SSE4.2 `crc32` instruction when available, slicing-by-8 fallback.
uint crc32c(scope const(ubyte)[] data, uint seed = 0) @trusted nothrow @nogc
{
    uint crc = ~seed;
    const(ubyte)* p = data.ptr;
    size_t len = data.length;

    version (LDC) version (X86_64)
    {
        import core.cpuid : sse42;
        if (!__ctfe && sse42)
            return crc32cHwSse42(crc, p, len);
    }

    while (len >= 8)
    {
        uint w0 = (cast(uint) p[0] | (cast(uint) p[1] << 8) | (cast(uint) p[2] << 16) | (cast(uint) p[3] << 24)) ^ crc;
        uint w1 = cast(uint) p[4] | (cast(uint) p[5] << 8) | (cast(uint) p[6] << 16) | (cast(uint) p[7] << 24);
        crc = CRC32C_TABLES[7][w0 & 0xFF]
            ^ CRC32C_TABLES[6][(w0 >> 8) & 0xFF]
            ^ CRC32C_TABLES[5][(w0 >> 16) & 0xFF]
            ^ CRC32C_TABLES[4][w0 >> 24]
            ^ CRC32C_TABLES[3][w1 & 0xFF]
            ^ CRC32C_TABLES[2][(w1 >> 8) & 0xFF]
            ^ CRC32C_TABLES[1][(w1 >> 16) & 0xFF]
            ^ CRC32C_TABLES[0][w1 >> 24];
        p += 8;
        len -= 8;
    }
    foreach (i; 0 .. len)
        crc = (crc >> 8) ^ CRC32C_TABLES[0][(crc ^ p[i]) & 0xFF];
    return ~crc;
}

/// Fast UTF-8 validator: 16-byte/8-byte ASCII fast-skip (SWAR) + exact RFC 3629 multi-byte validator.
/// Returns true iff `bytes` is valid UTF-8. Zero allocations, `@nogc nothrow pure`.
bool isValidUtf8(scope const(char)[] bytes) @trusted pure nothrow @nogc
{
    size_t i = 0;
    immutable size_t n = bytes.length;
    const(ubyte)* p = cast(const(ubyte)*) bytes.ptr;

    // Runtime-dispatched AVX2 32-byte ASCII fast-skip when available on LDC x86-64.
    if (!__ctfe && n >= 32)
    {
        version (LDC) version (X86_64)
        {
            import core.cpuid : avx2;
            if (avx2)
                i = skipAsciiAvx2(p, n);
            if (i >= n) return true;
        }
    }

    while (i < n)
    {
        // Fast ASCII skip: 16 bytes at a time via two 64-bit loads (zero high bits!)
        if (!__ctfe)
        {
            while (i + 16 <= n)
            {
                ulong w0 = *cast(const(ulong)*)(p + i);
                ulong w1 = *cast(const(ulong)*)(p + i + 8);
                if (((w0 | w1) & 0x8080_8080_8080_8080UL) != 0)
                    break;
                i += 16;
            }
            if (i >= n) return true;
        }

        ubyte b0 = p[i];
        if (b0 < 0x80)
        {
            ++i;
            continue;
        }
        if (b0 < 0xC2) return false; // stray continuation or overlong 2-byte lead
        if (b0 <= 0xDF)
        {
            if (i + 1 >= n) return false;
            if ((p[i + 1] & 0xC0) != 0x80) return false;
            i += 2;
        }
        else if (b0 <= 0xEF)
        {
            if (i + 2 >= n) return false;
            ubyte b1 = p[i + 1];
            ubyte b2 = p[i + 2];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return false;
            if (b0 == 0xE0 && b1 < 0xA0) return false; // overlong
            if (b0 == 0xED && b1 >= 0xA0) return false; // UTF-16 surrogate U+D800..U+DFFF
            i += 3;
        }
        else if (b0 <= 0xF4)
        {
            if (i + 3 >= n) return false;
            ubyte b1 = p[i + 1];
            ubyte b2 = p[i + 2];
            ubyte b3 = p[i + 3];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return false;
            if (b0 == 0xF0 && b1 < 0x90) return false; // overlong
            if (b0 == 0xF4 && b1 >= 0x90) return false; // > U+10FFFF
            i += 4;
        }
        else
            return false;
    }
    return true;
}

/// Fast Binary Stein GCD using hardware `bsf`/`tzcnt` (Lemire 2024 optimization).
ulong gcdFast(ulong u, ulong v) @safe pure nothrow @nogc
{
    if (u == 0) return v;
    if (v == 0) return u;
    immutable int shift = bsf(u | v);
    u >>= bsf(u);
    do
    {
        v >>= bsf(v);
        if (u > v)
        {
            ulong t = u;
            u = v;
            v = t;
        }
        v -= u;
    } while (v != 0);
    return u << shift;
}

unittest
{
    import std.digest.crc : crc32Of;
    import std.numeric : stdGcd = gcd;
    import std.utf : stdValidate = validate, UTFException;

    // Differential CRC32 IEEE vs Phobos std.digest.crc.crc32Of
    auto refMsg = cast(const(ubyte)[]) "123456789";
    assert(crc32Ieee(refMsg) == 0xCBF4_3926u);
    assert(crc32c(refMsg) == 0xE306_9283u); // official Castagnoli test vector

    ubyte[1024] buf;
    foreach (i, ref x; buf) x = cast(ubyte)(i * 37 + 13);
    foreach (L; [0, 1, 7, 8, 15, 16, 17, 63, 64, 255, 1024])
    {
        auto ph = crc32Of(buf[0 .. L]);
        uint phVal = cast(uint) ph[0] | (cast(uint) ph[1] << 8) | (cast(uint) ph[2] << 16) | (cast(uint) ph[3] << 24);
        assert(crc32Ieee(buf[0 .. L]) == phVal);
    }

    // Differential UTF-8 validation
    string[] validSamples = [
        "",
        "hello world",
        "The quick brown fox jumps over the lazy dog 0123456789!@#$%^&*()",
        "Héllo wörld — naïve café 日本語 🚀🔥",
        "\u007F\u0080\u07FF\u0800\uD7FF\uE000\uFFFF\U00010000\U0010FFFF"
    ];
    foreach (s; validSamples) assert(isValidUtf8(s));

    immutable(ubyte)[][] invalidSamples = [
        [0x80], [0xC0, 0xAF], [0xC1, 0xBF], // overlong 2-byte
        [0xE0, 0x80, 0xAF], [0xED, 0xA0, 0x80], [0xED, 0xBF, 0xBF], // overlong 3-byte & surrogates
        [0xF0, 0x80, 0x80, 0xAF], [0xF4, 0x90, 0x80, 0x80], // overlong 4-byte & >U+10FFFF
        [0xC2], [0xE2, 0x82], [0xF0, 0x9F, 0x9A], // truncated
        [0xFE], [0xFF]
    ];
    foreach (bad; invalidSamples) assert(!isValidUtf8(cast(const(char)[]) bad));

    // Differential CRC32C 3-way parallel SSE4.2 vs reference slicing-by-8 across stripe boundaries
    static uint refCrc32c(scope const(ubyte)[] data, uint seed = 0)
    {
        uint crc = ~seed;
        foreach (b; data)
            crc = (crc >> 8) ^ CRC32C_TABLES[0][(crc ^ b) & 0xFF];
        return ~crc;
    }
    ubyte[4104] bigBuf;
    foreach (i, ref x; bigBuf) x = cast(ubyte)(i * 131 + 7);
    foreach (L; [0, 1, 7, 8, 15, 255, 256, 511, 512, 767, 768, 769, 1024, 1535, 1536, 1537, 2304, 4096])
    {
        assert(crc32c(bigBuf[0 .. L]) == refCrc32c(bigBuf[0 .. L]));
        assert(crc32c(bigBuf[0 .. L], 0xA5A5_5A5Au) == refCrc32c(bigBuf[0 .. L], 0xA5A5_5A5Au));
        // Unaligned odd offset
        assert(crc32c(bigBuf[1 .. L + 1]) == refCrc32c(bigBuf[1 .. L + 1]));
    }

    // AVX2 cross-boundary UTF-8 tests (invalid byte at offsets 30, 31, 32, 33, 63, 64, 95, 96)
    char[128] asciiBuf;
    asciiBuf[] = 'A';
    assert(isValidUtf8(asciiBuf[]));
    foreach (pos; [0, 15, 16, 30, 31, 32, 33, 63, 64, 95, 96, 127])
    {
        auto tmp = asciiBuf;
        tmp[pos] = cast(char) 0x80;
        assert(!isValidUtf8(tmp[]));
    }
    // Valid multi-byte spanning 32-byte AVX2 boundary (offset 31..32)
    auto span = asciiBuf;
    span[31] = cast(char) 0xC3;
    span[32] = cast(char) 0xA9; // é
    assert(isValidUtf8(span[]));
    span[32] = cast(char) 0x20; // truncated lead at boundary
    assert(!isValidUtf8(span[]));

    // GCD differential
    foreach (ulong a; [0UL, 1, 2, 12, 48, 999999937, ulong.max, ulong.max - 1])
        foreach (ulong b; [0UL, 1, 3, 18, 1000000007, ulong.max])
            assert(gcdFast(a, b) == stdGcd(a, b));
}

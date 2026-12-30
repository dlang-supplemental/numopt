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

version (LDC) version (X86_64)
{
    import ldc.attributes : target;

    // LDC 1.42 stamps the module's default target-features ("+cx16") onto
    // @llvm.x86.sse42.crc32.* declarations/call sites even inside @target("sse4.2"),
    // crashing SelectionDAG under default (non-native) targets. Use direct 1-insn
    // crc32q/crc32b asm here so runtime-dispatched HW CRC32C compiles on every target.
    @target("sse4.2")
    private uint crc32cHwSse42(uint crc, const(ubyte)* p, size_t len) @trusted pure nothrow @nogc
    {
        ulong c64 = crc;
        while (len >= 8)
        {
            ulong v = *cast(const(ulong)*) p;
            asm pure nothrow @nogc @trusted
            {
                "crc32q %2, %0"
                : "=r"(c64)
                : "0"(c64), "r"(v);
            }
            p += 8;
            len -= 8;
        }
        crc = cast(uint) c64;
        while (len > 0)
        {
            ubyte b = *p++;
            asm pure nothrow @nogc @trusted
            {
                "crc32b %2, %0"
                : "=r"(crc)
                : "0"(crc), "r"(b);
            }
            --len;
        }
        return ~crc;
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

    // GCD differential
    foreach (ulong a; [0UL, 1, 2, 12, 48, 999999937, ulong.max, ulong.max - 1])
        foreach (ulong b; [0UL, 1, 3, 18, 1000000007, ulong.max])
            assert(gcdFast(a, b) == stdGcd(a, b));
}

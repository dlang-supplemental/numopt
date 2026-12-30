/**
 * rapidhash — official high-speed 64-bit folded-multiply non-cryptographic hash
 * (successor to wyhash by Nicolas De Carli, MIT/BSD-compatible).
 *
 * Replaces druntime's 32-bit MurmurHash3 / byte-by-byte FNV-1a on 64-bit targets.
 */
module numopt.hash;

import numopt.int128 : mul64x64;

@safe pure nothrow @nogc:

private enum ulong[3] RAPID_SECRET = [
    0x2d358dccaa6c78a5UL,
    0x8bb84b93962eacc9UL,
    0x4b33a62ed433d4a3UL,
];

pragma(inline, true)
private ulong rapidMix(ulong a, ulong b)
{
    auto p = mul64x64(a, b);
    return p.lo ^ p.hi;
}

pragma(inline, true)
private ulong rapidRead64(const(ubyte)* p) @trusted
{
    if (!__ctfe)
    {
        return *cast(const(ulong)*) p;
    }
    return cast(ulong) p[0]
        | (cast(ulong) p[1] << 8)
        | (cast(ulong) p[2] << 16)
        | (cast(ulong) p[3] << 24)
        | (cast(ulong) p[4] << 32)
        | (cast(ulong) p[5] << 40)
        | (cast(ulong) p[6] << 48)
        | (cast(ulong) p[7] << 56);
}

pragma(inline, true)
private ulong rapidRead32(const(ubyte)* p) @trusted
{
    if (!__ctfe)
    {
        return cast(ulong)(*cast(const(uint)*) p);
    }
    return cast(ulong) p[0]
        | (cast(ulong) p[1] << 8)
        | (cast(ulong) p[2] << 16)
        | (cast(ulong) p[3] << 24);
}

pragma(inline, true)
private ulong rapidReadSmall(const(ubyte)* p, size_t k) @trusted
{
    return (cast(ulong) p[0] << 56) | (cast(ulong) p[k >> 1] << 32) | cast(ulong) p[k - 1];
}

/// Compute 64-bit rapidhash of `data` with optional `seed`.
ulong rapidhash(scope const(ubyte)[] data, ulong seed = 0) @trusted
{
    seed ^= rapidMix(seed ^ RAPID_SECRET[0], RAPID_SECRET[1]) ^ data.length;
    const(ubyte)* p = data.ptr;
    size_t len = data.length;
    ulong a, b;

    if (len <= 16)
    {
        if (len >= 4)
        {
            const(ubyte)* plast = p + len - 4;
            a = (rapidRead32(p) << 32) | rapidRead32(plast);
            immutable size_t delta = (len & 24) >> (len >> 3);
            b = (rapidRead32(p + delta) << 32) | rapidRead32(plast - delta);
        }
        else if (len > 0)
        {
            a = rapidReadSmall(p, len);
            b = 0;
        }
        else
        {
            a = 0;
            b = 0;
        }
    }
    else
    {
        size_t i = len;
        if (i > 48)
        {
            ulong see1 = seed;
            ulong see2 = seed;
            do
            {
                seed = rapidMix(rapidRead64(p) ^ RAPID_SECRET[0], rapidRead64(p + 8) ^ seed);
                see1 = rapidMix(rapidRead64(p + 16) ^ RAPID_SECRET[1], rapidRead64(p + 24) ^ see1);
                see2 = rapidMix(rapidRead64(p + 32) ^ RAPID_SECRET[2], rapidRead64(p + 40) ^ see2);
                p += 48;
                i -= 48;
            }
            while (i >= 48);
            seed ^= see1 ^ see2;
        }
        if (i > 16)
        {
            seed = rapidMix(rapidRead64(p) ^ RAPID_SECRET[2], rapidRead64(p + 8) ^ seed ^ RAPID_SECRET[1]);
            if (i > 32)
            {
                seed = rapidMix(rapidRead64(p + 16) ^ RAPID_SECRET[2], rapidRead64(p + 24) ^ seed);
            }
        }
        a = rapidRead64(p + i - 16);
        b = rapidRead64(p + i - 8);
    }

    a ^= RAPID_SECRET[1];
    b ^= seed;
    auto m = mul64x64(a, b);
    return rapidMix(m.lo ^ RAPID_SECRET[0] ^ len, m.hi ^ RAPID_SECRET[1]);
}

/// Convenience overload for strings.
pragma(inline, true)
ulong rapidhash(scope const(char)[] s, ulong seed = 0) @trusted
{
    return rapidhash(cast(const(ubyte)[]) s, seed);
}

unittest
{
    import core.bitop : popcnt;
    // Determinism & distinctness across all length classes (0, 1, 3, 4, 8, 16, 17, 32, 33, 48, 49, 100, 4096)
    static immutable size_t[] lens = [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 96, 100, 4096];
    ubyte[4096] buf;
    foreach (i, ref x; buf) x = cast(ubyte)(i * 131 + 17);

    ulong prev = 0;
    foreach (L; lens)
    {
        ulong h = rapidhash(buf[0 .. L]);
        assert(h == rapidhash(buf[0 .. L]));
        assert(h != prev);
        assert(h != rapidhash(buf[0 .. L], 1));
        prev = h;
    }

    // Strict avalanche criterion check on 64-byte input: flipping 1 bit changes ~32/64 bits
    ubyte[64] msg = buf[0 .. 64];
    ulong base = rapidhash(msg[]);
    int totalFlips = 0;
    foreach (bit; 0 .. 64 * 8)
    {
        msg[bit >> 3] ^= cast(ubyte)(1 << (bit & 7));
        totalFlips += popcnt(base ^ rapidhash(msg[]));
        msg[bit >> 3] ^= cast(ubyte)(1 << (bit & 7));
    }
    double avgFlips = cast(double) totalFlips / (64 * 8);
    assert(avgFlips > 29.0 && avgFlips < 35.0);

    // CTFE works cleanly
    enum ctfeH = rapidhash("dlang numopt rapidhash");
    assert(ctfeH == rapidhash("dlang numopt rapidhash"));
}

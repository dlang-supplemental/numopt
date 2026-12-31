/**
 * Head-to-head benchmark: numopt vs Phobos 2.114.0 (run on both LDC 1.42 and DMD 2.114).
 */
module bench_numopt;

import core.stdc.stdio : printf;
import core.time : MonoTime;
import std.random : Mt19937, Mt19937_64;
static import std.math;

import numopt.int128;
import numopt.hash;
import numopt.random;
import numopt.sort;
import numopt.floatparse;
import numopt.floatfmt;
import numopt.math;
import numopt.fft;
import numopt.bigint;
import numopt.linalg;
import numopt.crc_utf;

private double nowMs() nothrow @nogc
{
    return MonoTime.currTime.ticks * 1000.0 / MonoTime.ticksPerSecond;
}

void main()
{
    // 1. Float format (Dragonbox-class vs Phobos sformat)
    enum NF = 100_000;
    auto vals = new double[NF];
    auto rng = Mt19937_64(42);
    foreach (i; 0 .. NF)
    {
        double m = cast(double)(rng.front >> 11) * (1.0 / cast(double)(1UL << 53));
        rng.popFront();
        int e = cast(int)(rng.front % 60) - 30;
        rng.popFront();
        vals[i] = std.math.ldexp(m + 0.5, e) * ((i & 1) ? -1.0 : 1.0);
    }

    char[64] buf;
    auto strs = new string[NF];
    double t0 = nowMs();
    size_t totLen = 0;
    foreach (r; 0 .. 5)
    {
        foreach (i; 0 .. NF)
        {
            auto s = formatDouble(vals[i], buf);
            if (r == 0) strs[i] = s.idup;
            totLen += s.length;
        }
    }
    double t1 = nowMs();
    printf("numopt_float_fmt_500k: %.3f ms (len=%zu)\n", t1 - t0, totLen);

    // 2. Float parse (Eisel-Lemire)
    t0 = nowMs();
    double psum = 0.0;
    foreach (r; 0 .. 5)
    {
        foreach (s; strs)
        {
            double v;
            parseDouble(s, v);
            psum += v;
        }
    }
    t1 = nowMs();
    printf("numopt_float_parse_500k: %.3f ms (chk=%.4g)\n", t1 - t0, psum);

    // 3. pdqsort + radixSort on 100k
    enum NS = 100_000;
    auto baseRand = new int[NS];
    auto baseSorted = new int[NS];
    auto baseRev = new int[NS];
    auto baseDup = new int[NS];
    foreach (i; 0 .. NS)
    {
        baseRand[i] = cast(int)(rng.front & 0x7fffffff); rng.popFront();
        baseSorted[i] = i;
        baseRev[i] = NS - i;
        baseDup[i] = cast(int)(rng.front % 5); rng.popFront();
    }
    auto work = new int[NS];
    auto scr = new int[NS];

    void benchSort(const(char)* name, const(int)[] src, int reps, bool useRadix)
    {
        double dt = 0.0;
        long chk = 0;
        foreach (r; 0 .. reps)
        {
            work[] = src[];
            double a = nowMs();
            if (useRadix) radixSort(work, scr);
            else pdqsort(work);
            double b = nowMs();
            dt += (b - a);
            chk += work[NS / 2] + work[0] + work[NS - 1];
        }
        printf("numopt_%s_100k_x%d: %.3f ms (chk=%lld)\n", name, reps, dt, chk);
    }
    benchSort("pdqsort_rand", baseRand, 10, false);
    benchSort("radix_rand", baseRand, 10, true);
    benchSort("pdqsort_sorted", baseSorted, 20, false);
    benchSort("pdqsort_rev", baseRev, 20, false);
    benchSort("pdqsort_dup5", baseDup, 20, false);

    // 4. AlphaDev branchless sort5
    auto smalls = new int[5 * 100_000];
    foreach (ref x; smalls) { x = cast(int) rng.front; rng.popFront(); }
    t0 = nowMs();
    long schk = 0;
    foreach (i; 0 .. 100_000)
    {
        auto sl = smalls[i * 5 .. i * 5 + 5];
        sort5(sl);
        schk += sl[2];
    }
    t1 = nowMs();
    printf("numopt_sort5_100k: %.3f ms (chk=%lld)\n", t1 - t0, schk);

    // 5. Bounded RNG (Xoshiro256++ + Lemire nearly-divisionless)
    auto xrng = Xoshiro256PlusPlus(12345);
    t0 = nowMs();
    ulong rsum = 0;
    foreach (i; 0 .. 5_000_000) rsum += uniformBounded(xrng, 1000u);
    t1 = nowMs();
    printf("numopt_rng_bounded_5M: %.3f ms (chk=%llu)\n", t1 - t0, cast(ulong) rsum);

    // 6. u128 mul64x64 & mul128 (with xor feedback so non-zero!)
    t0 = nowMs();
    ulong mchk = 0;
    ulong a = 0x123456789ABCDEF1UL, b = 0xFEDCBA9876543211UL;
    foreach (i; 0 .. 5_000_000)
    {
        auto p = mul64x64(a, b);
        a = p.lo ^ p.hi;
        b += 0x9E3779B97F4A7C15UL;
        mchk += a;
    }
    t1 = nowMs();
    printf("numopt_u128_mul64_5M: %.3f ms (chk=%llu)\n", t1 - t0, cast(ulong) mchk);

    t0 = nowMs();
    auto ca = U128(0x123456789ABCDEF1UL, 0x0F0E0D0C0B0A0908UL);
    auto cb = U128(0xFEDCBA9876543211UL, 0x0102030405060708UL);
    ulong mchk128 = 0;
    foreach (i; 0 .. 5_000_000)
    {
        ca = mul128(ca, cb);
        ca.lo ^= 1UL;
        cb.lo += 0x9E3779B97F4A7C15UL;
        mchk128 += ca.hi;
    }
    t1 = nowMs();
    printf("numopt_u128_mul128_5M: %.3f ms (chk=%llu)\n", t1 - t0, cast(ulong) mchk128);

    // 7. Elementary math (batch minimax polynomials)
    enum NM = 1_000_000;
    auto md = new double[NM];
    auto mo = new double[NM];
    auto msOut = new double[NM];
    foreach (i; 0 .. NM) md[i] = cast(double)(i % 1000) * 0.003 + 0.1;

    t0 = nowMs(); expBatch(md, mo); t1 = nowMs();
    double ms = 0; foreach (x; mo) ms += x;
    printf("numopt_math_exp_1M: %.3f ms (chk=%.4f)\n", t1 - t0, ms);

    t0 = nowMs(); logBatch(md, mo); t1 = nowMs();
    ms = 0; foreach (x; mo) ms += x;
    printf("numopt_math_log_1M: %.3f ms (chk=%.4f)\n", t1 - t0, ms);

    t0 = nowMs(); sinCosBatch(md, mo, msOut); t1 = nowMs();
    ms = 0; foreach (i; 0 .. NM) ms += mo[i] + msOut[i];
    printf("numopt_math_sincos_1M: %.3f ms (chk=%.4f)\n", t1 - t0, ms);

    t0 = nowMs(); cbrtBatch(md, mo); t1 = nowMs();
    ms = 0; foreach (x; mo) ms += x;
    printf("numopt_math_cbrt_1M: %.3f ms (chk=%.4f)\n", t1 - t0, ms);

    // 8. GCD (Binary Stein tzcnt)
    t0 = nowMs();
    ulong gsum = 0;
    foreach (i; 1 .. 500_001)
        gsum += gcdFast(cast(ulong) i * 2654435761UL + 17, cast(ulong) i * 11400714819323198485UL + 31);
    t1 = nowMs();
    printf("numopt_gcd_500k: %.3f ms (chk=%llu)\n", t1 - t0, cast(ulong) gsum);

    // 9. rapidhash
    auto hbuf = new ubyte[65536];
    foreach (i; 0 .. hbuf.length) hbuf[i] = cast(ubyte)(i * 31 + 17);
    foreach (sz; [8, 32, 256, 4096, 65536])
    {
        int reps = 65536 * 256 / sz;
        auto sl = hbuf[0 .. sz];
        t0 = nowMs();
        ulong h = 0;
        foreach (r; 0 .. reps) h ^= rapidhash(sl, h);
        t1 = nowMs();
        double gb = (cast(double) sz * reps) / ((t1 - t0) * 1e6);
        printf("numopt_rapidhash_%dB: %.3f ms (%.2f GB/s, chk=%llu)\n", sz, t1 - t0, gb, cast(ulong) h);
    }

    // 10. CRC32 IEEE (slicing-by-16) & CRC32C (HW SSE4.2)
    // Chain `cchk` as seed and mutate one byte per iteration to prevent pure-hoisting / XOR cancellation.
    // All throughput numbers use decimal SI GB/s (1e9 bytes/sec), matching rapidhash above.
    t0 = nowMs();
    uint cchk = 0;
    foreach (r; 0 .. 1024)
    {
        hbuf[r & 63] ^= 1;
        cchk = crc32Ieee(hbuf, cchk);
    }
    t1 = nowMs();
    printf("numopt_crc32_ieee_64MiB: %.3f ms (%.2f GB/s, chk=%u)\n", t1 - t0, (cast(double) hbuf.length * 1024.0) / ((t1 - t0) * 1e6), cchk);

    t0 = nowMs();
    cchk = 0;
    foreach (r; 0 .. 1024)
    {
        hbuf[r & 63] ^= 1;
        cchk = crc32c(hbuf, cchk);
    }
    t1 = nowMs();
    printf("numopt_crc32c_hw_64MiB: %.3f ms (%.2f GB/s, chk=%u)\n", t1 - t0, (cast(double) hbuf.length * 1024.0) / ((t1 - t0) * 1e6), cchk);

    // 11. Fast UTF-8 validate (64MiB ASCII; mutate across full buffer to defeat loop peeling/hoisting)
    auto ustr = new char[65536];
    foreach (i; 0 .. ustr.length) ustr[i] = cast(char)('a' + (i % 26));
    t0 = nowMs();
    size_t vchk = 0;
    foreach (r; 0 .. 1024)
    {
        ustr[(r * 4099) & (ustr.length - 1)] = cast(char)('a' + (r % 26));
        vchk += isValidUtf8(ustr) ? ustr.length : 0;
    }
    t1 = nowMs();
    printf("numopt_utf8_validate_ascii_64MiB: %.3f ms (%.2f GB/s, chk=%zu)\n", t1 - t0, (cast(double) ustr.length * 1024.0) / ((t1 - t0) * 1e6), vchk);

    // 12. FFT (radix-4 rfft 4096 and 65536)
    foreach (n; [4096, 65536])
    {
        auto sig = new double[n];
        foreach (i; 0 .. n) sig[i] = std.math.sin(i * 0.01) + std.math.cos(i * 0.07);
        auto halfPlan = FftPlan(n / 2);
        auto outBuf = new C64[n];
        auto workBuf = new C64[n / 2];
        int reps = (n == 4096) ? 200 : 10;
        t0 = nowMs();
        double fchk = 0;
        foreach (r; 0 .. reps) { rfft(halfPlan, sig, outBuf, workBuf); fchk += outBuf[1].re; }
        t1 = nowMs();
        printf("numopt_rfft_%d_x%d: %.3f ms (chk=%.4f)\n", n, reps, t1 - t0, fchk);
    }

    // 13. BigInt 64-bit limbs (Schoolbook / Karatsuba / Toom-3 / 3-prime NTT)
    foreach (bits; [256, 2048, 16384, 65536])
    {
        size_t nLimbs = bits / 64;
        auto ba = new ulong[nLimbs];
        auto bb = new ulong[nLimbs];
        foreach (i; 0 .. nLimbs) { ba[i] = xrng.next(); bb[i] = xrng.next(); }
        ba[$ - 1] |= 1UL << 63;
        bb[$ - 1] |= 1UL << 63;
        auto prod = new ulong[2 * nLimbs];
        int reps = (bits <= 256) ? 50000 : (bits <= 2048) ? 5000 : (bits <= 16384) ? 200 : 20;
        t0 = nowMs();
        foreach (r; 0 .. reps) mulBig(prod, ba, bb);
        t1 = nowMs();
        printf("numopt_bigint_mul_%db_x%d: %.3f ms (top=%llu)\n", bits, reps, t1 - t0, cast(ulong) prod[$ - 1]);

        int dreps = (bits <= 256) ? 20000 : (bits <= 2048) ? 2000 : (bits <= 16384) ? 50 : 5;
        auto num = prod.dup;
        addInplace(num, 7UL);
        ulong[] q, rem;
        t0 = nowMs();
        foreach (r; 0 .. dreps) divModBig(num, ba, q, rem);
        t1 = nowMs();
        printf("numopt_bigint_div_%db_x%d: %.3f ms (len=%zu)\n", bits, dreps, t1 - t0, q.length);
    }

    // 14. GEMM 256x256 float (4x8 register-blocked microkernel)
    enum N_MAT = 256;
    auto A = new float[N_MAT * N_MAT];
    auto B = new float[N_MAT * N_MAT];
    auto C = new float[N_MAT * N_MAT];
    foreach (i; 0 .. N_MAT * N_MAT) { A[i] = cast(float)((i % 97) - 48) * 0.01f; B[i] = cast(float)((i % 89) - 44) * 0.01f; }
    t0 = nowMs();
    foreach (r; 0 .. 20) gemmFloat(A, B, C, N_MAT, N_MAT, N_MAT);
    t1 = nowMs();
    printf("numopt_gemm_tiled_256: %.3f ms (chk=%.4f)\n", t1 - t0, C[N_MAT * N_MAT - 1]);

    // 15. AlphaEvolve 48-mult vs naive 64-mult 4x4 complex matmul (100k iterations)
    C64[16] mA, mB, mC;
    foreach (i; 0 .. 16) { mA[i] = C64(i * 0.1 + 0.2, i * 0.05 - 0.1); mB[i] = C64(i * 0.07 - 0.3, i * 0.11 + 0.1); }
    t0 = nowMs();
    double aechk = 0;
    foreach (r; 0 .. 100_000) { matmul4x4ComplexAlphaEvolve(mA, mB, mC); aechk += mC[0].re; mA[0].re += 1e-9; }
    t1 = nowMs();
    printf("numopt_ae48_4x4c_100k: %.3f ms (chk=%.4f)\n", t1 - t0, aechk);

    foreach (i; 0 .. 16) { mA[i] = C64(i * 0.1 + 0.2, i * 0.05 - 0.1); mB[i] = C64(i * 0.07 - 0.3, i * 0.11 + 0.1); }
    t0 = nowMs();
    aechk = 0;
    foreach (r; 0 .. 100_000) { matmul4x4ComplexNaive(mA, mB, mC); aechk += mC[0].re; mA[0].re += 1e-9; }
    t1 = nowMs();
    printf("numopt_naive64_4x4c_100k: %.3f ms (chk=%.4f)\n", t1 - t0, aechk);
}

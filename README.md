# numopt

High-performance, `@nogc nothrow pure` D numerical and algorithmic optimization library covering modern breakthroughs (1960–2026) currently missing from Phobos 2.114 and druntime. Compiles and passes all unittests on **both DMD and LDC**.

## Modules

1. `numopt.int128` — 128-bit unsigned arithmetic (3× 64-bit `mul128`, pure LLVM IR `i128` multiply on LDC / `mulq` on DMD), Granlund–Montgomery fast division, Lemire direct remainder, exact divisibility.
2. `numopt.floatparse` — Eisel–Lemire (`fast_float`) exact IEEE-754 `double` parser with CTFE 128-bit `POW5_TABLE` and exact decimal fallback (`strtod`).
3. `numopt.floatfmt` — Schubfach (Giulietti 2020) shortest round-trip IEEE-754 `double` formatter + fast integer formatter.
4. `numopt.sort` — AlphaDev branchless `sort2`–`sort5` networks, Orson Peters' `pdqsort` (cutoff 24 + BlockQuicksort partitioning), LSD Radix Sort.
5. `numopt.hash` — `rapidhash` 64-bit folded multiply hash (official successor to `wyhash`).
6. `numopt.random` — `SplitMix64`, `Xoshiro256PlusPlus`, `Pcg64Dxsm`, Lemire (2019) nearly-divisionless unbiased bounded RNG, fast `uniform01`, Gaussian pair generator.
7. `numopt.bigint` — 64-bit `ulong` limb BigInt engine: Schoolbook → Karatsuba → Bodrato Toom-Cook 3 → 3-prime NTT/CRT (O(n log n)), Knuth Algorithm D 64-bit division, Binary Stein GCD.
8. `numopt.math` — Cody–Waite range-reduced minimax polynomial scalar & batch (`exp`, `log`, `sin`, `cos`, `sinCos`, `cbrt`).
9. `numopt.fft` — Precomputed-plan Radix-4 FFT, real FFT (`rfft`), Bluestein chirp-Z arbitrary-length FFT.
10. `numopt.linalg` — Cache-blocked, register-tiled SIMD GEMM (`gemmFloat`, `gemmDouble`), AlphaEvolve (2025) verified rank-48 4×4 complex matmul, 4-accumulator unrolled `dotProductFast`/`dotProductFastF`.
11. `numopt.crc_utf` — Slicing-by-16 IEEE CRC32, `@target("sse4.2")` runtime-dispatched HW CRC32C with slicing-by-8 fallback, SWAR 16-byte ASCII-skip UTF-8 validator, Binary Stein GCD.

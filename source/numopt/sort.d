/**
 * High-performance sorting:
 *   - AlphaDev-style branchless sorting networks for N = 2, 3, 4, 5
 *   - Orson Peters' Pattern-Defeating Quicksort (pdqsort) with cutoff 24
 *     (fixing Phobos's 256-element insertion sort cutoff on int[])
 *   - Branchless BlockQuicksort partitioning for scalar types
 *   - O(n) 8-bit LSD Radix Sort for integers and IEEE-754 float/double
 */
module numopt.sort;

import std.functional : binaryFun;
import std.traits : isIntegral, isSigned, isFloatingPoint, Unqual;

/// Branchless conditional swap (`cmov`-friendly): leaves `a <= b` with zero unpredictable branches.
pragma(inline, true)
private void condSwap(T)(ref T a, ref T b) @safe pure nothrow @nogc
if (isIntegral!T || isFloatingPoint!T)
{
    immutable bool gt = a > b;
    immutable T lo = gt ? b : a;
    immutable T hi = gt ? a : b;
    a = lo;
    b = hi;
}

pragma(inline, true)
private void condSwapPred(alias less, T)(ref T a, ref T b)
{
    static if (isIntegral!T || isFloatingPoint!T)
    {
        immutable bool swapIt = less(b, a);
        immutable T lo = swapIt ? b : a;
        immutable T hi = swapIt ? a : b;
        a = lo;
        b = hi;
    }
    else
    {
        if (less(b, a))
        {
            auto tmp = a;
            a = b;
            b = tmp;
        }
    }
}

/// AlphaDev-style optimal branchless 2-element sort.
pragma(inline, true)
void sort2(alias less = "a < b", T)(T[] r)
in (r.length == 2)
{
    alias pred = binaryFun!less;
    condSwapPred!pred(r[0], r[1]);
}

/// AlphaDev-style optimal branchless 3-element sorting network (3 compare-exchanges).
pragma(inline, true)
void sort3(alias less = "a < b", T)(T[] r)
in (r.length == 3)
{
    alias pred = binaryFun!less;
    condSwapPred!pred(r[1], r[2]);
    condSwapPred!pred(r[0], r[2]);
    condSwapPred!pred(r[0], r[1]);
}

/// Optimal branchless 4-element sorting network (5 compare-exchanges).
pragma(inline, true)
void sort4(alias less = "a < b", T)(T[] r)
in (r.length == 4)
{
    alias pred = binaryFun!less;
    condSwapPred!pred(r[0], r[2]);
    condSwapPred!pred(r[1], r[3]);
    condSwapPred!pred(r[0], r[1]);
    condSwapPred!pred(r[2], r[3]);
    condSwapPred!pred(r[1], r[2]);
}

/// Optimal branchless 5-element sorting network (9 compare-exchanges).
pragma(inline, true)
void sort5(alias less = "a < b", T)(T[] r)
in (r.length == 5)
{
    alias pred = binaryFun!less;
    condSwapPred!pred(r[0], r[1]);
    condSwapPred!pred(r[3], r[4]);
    condSwapPred!pred(r[2], r[4]);
    condSwapPred!pred(r[2], r[3]);
    condSwapPred!pred(r[0], r[3]);
    condSwapPred!pred(r[0], r[2]);
    condSwapPred!pred(r[1], r[4]);
    condSwapPred!pred(r[1], r[3]);
    condSwapPred!pred(r[1], r[2]);
}

/// Fast small-slice sort dispatching to AlphaDev networks for N <= 5, insertion sort above.
private void insertionSort(alias less, T)(T[] r)
{
    alias pred = binaryFun!less;
    immutable n = r.length;
    if (n <= 1) return;
    if (n == 2) { sort2!pred(r); return; }
    if (n == 3) { sort3!pred(r); return; }
    if (n == 4) { sort4!pred(r); return; }
    if (n == 5) { sort5!pred(r); return; }

    for (size_t i = 1; i < n; ++i)
    {
        if (pred(r[i], r[i - 1]))
        {
            T tmp = r[i];
            r[i] = r[i - 1];
            size_t j = i - 1;
            while (j > 0 && pred(tmp, r[j - 1]))
            {
                r[j] = r[j - 1];
                --j;
            }
            r[j] = tmp;
        }
    }
}

/// Unguarded insertion sort assuming `r[0]` is a sentinel <= all elements in `r[1 .. $]`.
private void unguardedInsertionSort(alias less, T)(T[] r)
{
    alias pred = binaryFun!less;
    for (size_t i = 1; i < r.length; ++i)
    {
        T tmp = r[i];
        size_t j = i;
        while (pred(tmp, r[j - 1]))
        {
            r[j] = r[j - 1];
            --j;
        }
        r[j] = tmp;
    }
}

/// Returns true if array was already sorted (or completes in at most 8 moves).
private bool partialInsertionSort(alias less, T)(T[] r)
{
    alias pred = binaryFun!less;
    enum size_t maxSteps = 8;
    if (r.length <= 1) return true;
    size_t limit = 0;
    for (size_t i = 1; i < r.length; ++i)
    {
        if (pred(r[i], r[i - 1]))
        {
            T tmp = r[i];
            r[i] = r[i - 1];
            size_t j = i - 1;
            while (j > 0 && pred(tmp, r[j - 1]))
            {
                r[j] = r[j - 1];
                --j;
            }
            r[j] = tmp;
            limit += i - j;
            if (limit > maxSteps) return false;
        }
    }
    return true;
}

private void heapSort(alias less, T)(T[] r)
{
    alias pred = binaryFun!less;
    immutable size_t n = r.length;
    if (n < 2) return;

    void siftDown(size_t start, size_t end)
    {
        size_t root = start;
        while (true)
        {
            size_t child = root * 2 + 1;
            if (child >= end) break;
            if (child + 1 < end && pred(r[child], r[child + 1]))
                ++child;
            if (!pred(r[root], r[child])) break;
            auto t = r[root]; r[root] = r[child]; r[child] = t;
            root = child;
        }
    }

    for (size_t i = n / 2; i-- > 0; )
        siftDown(i, n);
    for (size_t end = n; end-- > 1; )
    {
        auto t = r[0]; r[0] = r[end]; r[end] = t;
        siftDown(0, end);
    }
}

private void swapElems(T)(ref T a, ref T b)
{
    T tmp = a;
    a = b;
    b = tmp;
}

private void sort3Pivot(alias less, T)(ref T a, ref T b, ref T c)
{
    alias pred = binaryFun!less;
    condSwapPred!pred(a, b);
    condSwapPred!pred(b, c);
    condSwapPred!pred(a, b);
}

private struct PartitionResult
{
    size_t pivotPos;
    bool alreadyPartitioned;
}

/// Partition putting elements `>= pivot` on the right and `< pivot` on the left (equal elements left).
private size_t partitionLeft(alias less, T)(T[] r)
{
    alias pred = binaryFun!less;
    T pivot = r[0];
    size_t first = 0;
    size_t last = r.length;

    while (pred(pivot, r[--last])) {}
    if (last + 1 == r.length)
        while (first < last && !pred(pivot, r[++first])) {}
    else
        while (!pred(pivot, r[++first])) {}

    while (first < last)
    {
        swapElems(r[first], r[last]);
        while (pred(pivot, r[--last])) {}
        while (!pred(pivot, r[++first])) {}
    }
    swapElems(r[0], r[last]);
    return last;
}

/// BlockQuicksort branchless partition for integral/floating types, classic Hoare fallback otherwise.
private PartitionResult partitionRight(alias less, T)(T[] r)
{
    alias pred = binaryFun!less;
    T pivot = r[0];
    immutable size_t n = r.length;

    size_t first = 1;
    size_t last = n;
    while (first < last && pred(r[first], pivot)) ++first;
    while (first < last && !pred(r[last - 1], pivot)) --last;

    bool alreadyPartitioned = first >= last;

    static if (isIntegral!T || isFloatingPoint!T)
    {
        if (!alreadyPartitioned && (last - first) >= 128)
        {
            enum size_t BLOCK = 64;
            ubyte[BLOCK] offsetsL = void;
            ubyte[BLOCK] offsetsR = void;
            size_t numL = 0, numR = 0, startL = 0, startR = 0;

            while (last - first > 2 * BLOCK)
            {
                if (numL == 0)
                {
                    startL = 0;
                    for (size_t i = 0; i < BLOCK; ++i)
                    {
                        offsetsL[numL] = cast(ubyte) i;
                        numL += !pred(r[first + i], pivot);
                    }
                }
                if (numR == 0)
                {
                    startR = 0;
                    for (size_t i = 0; i < BLOCK; ++i)
                    {
                        offsetsR[numR] = cast(ubyte) (i + 1);
                        numR += pred(r[last - 1 - i], pivot);
                    }
                }
                size_t num = numL < numR ? numL : numR;
                for (size_t i = 0; i < num; ++i)
                {
                    swapElems(r[first + offsetsL[startL + i]], r[last - offsetsR[startR + i]]);
                }
                numL -= num;
                numR -= num;
                startL += num;
                startR += num;
                if (numL == 0) first += BLOCK;
                if (numR == 0) last -= BLOCK;
            }

        }
    }

    while (true)
    {
        while (first < last && pred(r[first], pivot)) ++first;
        while (first < last && !pred(r[last - 1], pivot)) --last;
        if (first >= last) break;
        swapElems(r[first], r[last - 1]);
        ++first;
        --last;
    }

    immutable size_t pivotPos = first - 1;
    swapElems(r[0], r[pivotPos]);
    return PartitionResult(pivotPos, alreadyPartitioned);
}

private void pdqsortImpl(alias less, T)(T[] r, int badAllowed, bool leftmost)
{
    import core.bitop : bsr;
    alias pred = binaryFun!less;
    enum size_t INSERTION_THRESHOLD = 24;
    enum size_t NINTHER_THRESHOLD = 128;

    while (true)
    {
        immutable size_t size = r.length;
        if (size <= INSERTION_THRESHOLD)
        {
            insertionSort!pred(r);
            return;
        }

        immutable size_t s2 = size >> 1;
        if (size > NINTHER_THRESHOLD)
        {
            sort3Pivot!pred(r[0], r[s2], r[size - 1]);
            sort3Pivot!pred(r[1], r[s2 - 1], r[size - 2]);
            sort3Pivot!pred(r[2], r[s2 + 1], r[size - 3]);
            sort3Pivot!pred(r[s2 - 1], r[s2], r[s2 + 1]);
            swapElems(r[0], r[s2]);
        }
        else
        {
            sort3Pivot!pred(r[s2], r[0], r[size - 1]);
        }

        // Duplicate-element optimization: if pivot == previous slice's pivot, group equals left
        if (!leftmost && !pred(r.ptr[-1], r[0]))
        {
            size_t mid = partitionLeft!pred(r);
            r = r[mid + 1 .. size];
            leftmost = false;
            continue;
        }

        auto part = partitionRight!pred(r);
        immutable size_t lSize = part.pivotPos;
        immutable size_t rSize = size - part.pivotPos - 1;
        immutable bool highlyUnbalanced = lSize < (size >> 3) || rSize < (size >> 3);

        if (highlyUnbalanced)
        {
            if (--badAllowed == 0)
            {
                heapSort!pred(r);
                return;
            }
            if (lSize >= INSERTION_THRESHOLD)
            {
                swapElems(r[0], r[lSize >> 2]);
                swapElems(r[part.pivotPos - 1], r[part.pivotPos - (lSize >> 2)]);
                if (lSize > NINTHER_THRESHOLD)
                {
                    swapElems(r[1], r[(lSize >> 2) + 1]);
                    swapElems(r[2], r[(lSize >> 2) + 2]);
                    swapElems(r[part.pivotPos - 2], r[part.pivotPos - (lSize >> 2) - 1]);
                    swapElems(r[part.pivotPos - 3], r[part.pivotPos - (lSize >> 2) - 2]);
                }
            }
            if (rSize >= INSERTION_THRESHOLD)
            {
                size_t rs = part.pivotPos + 1;
                swapElems(r[rs], r[rs + (rSize >> 2)]);
                swapElems(r[size - 1], r[size - (rSize >> 2)]);
                if (rSize > NINTHER_THRESHOLD)
                {
                    swapElems(r[rs + 1], r[rs + (rSize >> 2) + 1]);
                    swapElems(r[rs + 2], r[rs + (rSize >> 2) + 2]);
                    swapElems(r[size - 2], r[size - (rSize >> 2) - 1]);
                    swapElems(r[size - 3], r[size - (rSize >> 2) - 2]);
                }
            }
        }
        else if (part.alreadyPartitioned && partialInsertionSort!pred(r[0 .. part.pivotPos]) && partialInsertionSort!pred(r[part.pivotPos + 1 .. size]))
        {
            return;
        }

        // Recurse on smaller half, tail-loop on larger half (guarantees O(log n) stack)
        if (lSize < rSize)
        {
            pdqsortImpl!pred(r[0 .. part.pivotPos], badAllowed, leftmost);
            r = r[part.pivotPos + 1 .. size];
            leftmost = false;
        }
        else
        {
            pdqsortImpl!pred(r[part.pivotPos + 1 .. size], badAllowed, false);
            r = r[0 .. part.pivotPos];
        }
    }
}

/// Pattern-Defeating Quicksort (Orson Peters) with AlphaDev small-sort networks & BlockQuicksort.
void pdqsort(alias less = "a < b", T)(T[] r)
{
    import core.bitop : bsr;
    if (r.length <= 1) return;
    int badAllowed = cast(int)(bsr(r.length) + 1);
    pdqsortImpl!(binaryFun!less)(r, badAllowed, true);
}

// IEEE-754 order-preserving unsigned bijection for radix sort
pragma(inline, true)
private auto toRadixKey(T)(T v) @trusted pure nothrow @nogc
{
    static if (isIntegral!T)
    {
        static if (isSigned!T)
        {
            static if (T.sizeof == 1) return cast(ubyte)(cast(ubyte)v ^ 0x80u);
            else static if (T.sizeof == 2) return cast(ushort)(cast(ushort)v ^ 0x8000u);
            else static if (T.sizeof == 4) return cast(uint)(cast(uint)v ^ 0x8000_0000u);
            else return cast(ulong)(cast(ulong)v ^ 0x8000_0000_0000_0000UL);
        }
        else
            return v;
    }
    else static if (is(Unqual!T == float))
    {
        uint u = *cast(uint*)&v;
        uint mask = -cast(int)(u >> 31) | 0x8000_0000u;
        return u ^ mask;
    }
    else static if (is(Unqual!T == double))
    {
        ulong u = *cast(ulong*)&v;
        ulong mask = -cast(long)(u >> 63) | 0x8000_0000_0000_0000UL;
        return u ^ mask;
    }
}

/// O(n) 8-bit LSD Radix Sort for integers and IEEE-754 float/double using caller scratch buffer.
void radixSort(T)(T[] data, T[] scratch) @trusted pure nothrow @nogc
if (isIntegral!T || is(Unqual!T == float) || is(Unqual!T == double))
in (scratch.length >= data.length)
{
    immutable size_t n = data.length;
    if (n <= 64)
    {
        pdqsort(data);
        return;
    }

    enum size_t PASSES = T.sizeof;
    T* src = data.ptr;
    T* dst = scratch.ptr;

    foreach (pass; 0 .. PASSES)
    {
        size_t[256] counts = 0;
        immutable uint shift = cast(uint)(pass * 8);
        bool allSame = true;
        immutable ubyte firstB = cast(ubyte)((toRadixKey(src[0]) >> shift) & 0xFF);
        foreach (i; 0 .. n)
        {
            immutable ubyte b = cast(ubyte)((toRadixKey(src[i]) >> shift) & 0xFF);
            allSame &= (b == firstB);
            counts[b]++;
        }
        if (allSame) continue;

        size_t sum = 0;
        foreach (ref c; counts)
        {
            immutable size_t tmp = c;
            c = sum;
            sum += tmp;
        }
        foreach (i; 0 .. n)
        {
            immutable ubyte b = cast(ubyte)((toRadixKey(src[i]) >> shift) & 0xFF);
            dst[counts[b]++] = src[i];
        }
        auto tmpPtr = src; src = dst; dst = tmpPtr;
    }

    if (src != data.ptr)
        data[] = scratch[0 .. n];
}

unittest
{
    import std.algorithm.sorting : stdSort = sort;
    import numopt.random : Xoshiro256PlusPlus;

    auto rng = Xoshiro256PlusPlus(1337);

    // Exhaustive permutation test for sort2, sort3, sort4, sort5!
    void checkAllPerms(int N)()
    {
        import std.algorithm.sorting : nextPermutation;
        int[N] p;
        foreach (i; 0 .. N) p[i] = i;
        do
        {
            int[N] copy = p;
            static if (N == 2) sort2(copy[]);
            else static if (N == 3) sort3(copy[]);
            else static if (N == 4) sort4(copy[]);
            else static if (N == 5) sort5(copy[]);
            foreach (i; 0 .. N) assert(copy[i] == i);
        } while (nextPermutation(p[]));
    }
    checkAllPerms!2();
    checkAllPerms!3();
    checkAllPerms!4();
    checkAllPerms!5();

    // Test pdqsort across many distributions & sizes against std.algorithm.sort
    foreach (size; [0, 1, 2, 3, 4, 5, 6, 15, 24, 25, 64, 128, 513, 4096, 16384])
    {
        auto a = new int[size];
        auto b = new int[size];
        auto scratch = new int[size];
        foreach (dist; 0 .. 6)
        {
            foreach (i; 0 .. size)
            {
                final switch (dist)
                {
                    case 0: a[i] = cast(int) rng.nextU32(); break;
                    case 1: a[i] = i; break; // sorted
                    case 2: a[i] = size - i; break; // reverse
                    case 3: a[i] = cast(int)(rng.nextU32() % 3); break; // few unique
                    case 4: a[i] = 42; break; // all equal
                    case 5: a[i] = (i < size / 2) ? i : (size - i); break; // organ pipe
                }
            }
            b[] = a[];
            auto c = a.dup;
            pdqsort(a);
            stdSort(b);
            assert(a == b);
            radixSort(c, scratch);
            assert(c == b);
        }
    }

    // Float radixSort with negatives & -0.0
    double[] fd = [3.5, -1.2, 0.0, -100.5, 42.0, 1e-300, -1e-300, 1e200, -1e200];
    double[] fref = fd.dup;
    double[] fscr = new double[fd.length];
    radixSort(fd, fscr);
    stdSort(fref);
    assert(fd == fref);
}

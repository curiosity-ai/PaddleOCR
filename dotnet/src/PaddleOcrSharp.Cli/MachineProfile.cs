using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace PaddleOcrSharp.Cli;

/// <summary>
/// What this machine can actually do, measured before any model is loaded.
/// </summary>
/// <remarks>
/// <para>
/// A shared virtual machine's throughput is not a constant. The core count is whatever the
/// hypervisor is willing to schedule, the clock moves with the host's thermal and AVX-512 licence
/// state, and a noisy neighbour can halve the memory bandwidth between one run and the next. A
/// stage time in milliseconds is therefore not comparable across runs, and comparing an
/// optimisation's "before" against its "after" on different days is how a regression gets
/// recorded as a win.
/// </para>
/// <para>
/// So every benchmark run starts by measuring the machine itself: the FMA rate the hardware will
/// actually sustain, at both vector widths and at one and every thread, and the read bandwidth at
/// each level of the hierarchy. The model stages are then reported as a fraction of those
/// ceilings as well as in milliseconds, which is the figure that means the same thing tomorrow.
/// </para>
/// </remarks>
public sealed record MachineProfile
{
    /// <summary>Single-threaded 512-bit FMA rate, GFLOP/s; zero when the width is unavailable.</summary>
    public required double Vector512SingleThread { get; init; }

    /// <summary>Single-threaded 256-bit FMA rate, GFLOP/s.</summary>
    public required double Vector256SingleThread { get; init; }

    /// <summary>All-thread FMA rate at the widest available vector, GFLOP/s.</summary>
    public required double VectorAllThreads { get; init; }

    /// <summary>Spread of the FMA measurement, as a fraction of the best sample.</summary>
    /// <remarks>
    /// The honest error bar on everything else. Above a few percent the machine is busy with
    /// something else and the run's stage times should be read as an upper bound.
    /// </remarks>
    public required double FmaJitter { get; init; }

    /// <summary>Read bandwidth from a buffer that fits in L1, GB/s.</summary>
    public required double L1ReadBandwidth { get; init; }

    /// <summary>Read bandwidth from a buffer sized for L2, GB/s.</summary>
    public required double L2ReadBandwidth { get; init; }

    /// <summary>Read bandwidth from a buffer sized for the last-level cache, GB/s.</summary>
    public required double L3ReadBandwidth { get; init; }

    /// <summary>Single-threaded read bandwidth from a buffer far larger than any cache, GB/s.</summary>
    public required double DramReadBandwidth { get; init; }

    /// <summary>All-thread read bandwidth from memory, GB/s.</summary>
    public required double DramReadBandwidthAllThreads { get; init; }

    /// <summary>Threads the measurement used.</summary>
    public required int Threads { get; init; }

    /// <summary>Widest vector the runtime's own policy will use, in bits.</summary>
    public required int VectorWidth { get; init; }

    /// <summary>Widest vector the hardware will actually run, in bits.</summary>
    /// <remarks>
    /// Wider than <see cref="VectorWidth"/> whenever the ISA is present but the runtime's
    /// preferred width is narrower, which is the default on every AVX-512 machine. The kernels
    /// use this one.
    /// </remarks>
    public required int WidestUsableBits { get; init; }

    /// <summary>The processor's own name for itself, or the architecture where it has none.</summary>
    public required string Processor { get; init; }

    /// <summary>
    /// The instruction sets that decide which kernels run: what the runtime exposes, plus what the
    /// processor reports and .NET has no intrinsics for, marked with an asterisk.
    /// </summary>
    public required string[] Features { get; init; }

    private static string ProcessorName()
    {
        if (!X86Base.IsSupported)
        {
            return System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString();
        }

        Span<int> words = stackalloc int[12];
        for (int i = 0; i < 3; i++)
        {
            (words[i * 4], words[(i * 4) + 1], words[(i * 4) + 2], words[(i * 4) + 3]) =
                X86Base.CpuId(unchecked((int)0x80000002) + i, 0);
        }

        return System.Text.Encoding.ASCII.GetString(MemoryMarshal.AsBytes(words)).Trim('\0', ' ');
    }

    private static string[] DetectFeatures()
    {
        var features = new List<string>();
        void Add(bool present, string name)
        {
            if (present)
            {
                features.Add(name);
            }
        }

        Add(Avx2.IsSupported, "avx2");
        Add(Fma.IsSupported, "fma");
        Add(Avx512F.IsSupported, "avx512f");
        Add(Avx512BW.IsSupported, "avx512bw");
        Add(Avx512Vbmi.IsSupported, "avx512vbmi");
        Add(AvxVnni.IsSupported, "avx-vnni");
        Add(System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported, "neon");
        Add(System.Runtime.Intrinsics.Arm.Dp.IsSupported, "dotprod");
        if (X86Base.IsSupported && X86Base.CpuId(0, 0).Eax >= 7)
        {
            (int maximum, _, _, int edx) = X86Base.CpuId(7, 0);
            Add((edx & (1 << 23)) != 0, "avx512-fp16*");
            Add((edx & (1 << 24)) != 0, "amx-tile*");
            Add((edx & (1 << 25)) != 0, "amx-int8*");
            Add((edx & (1 << 22)) != 0, "amx-bf16*");
            Add(maximum >= 1 && (X86Base.CpuId(7, 1).Eax & (1 << 5)) != 0, "avx512-bf16*");
        }

        return [.. features];
    }

    /// <summary>
    /// Estimated clock, in GHz. Every AVX2 core with FMA retires two 256-bit FMAs a cycle, so the
    /// 256-bit rate fixes the clock and the 512-bit rate then says how many ports are that wide.
    /// </summary>
    public double EstimatedClockGhz => Vector256SingleThread / (8 * 2.0 * 2);

    /// <summary>How many FMAs of the widest vector the core retires per cycle.</summary>
    public int FmaPorts => Vector512SingleThread <= 0 || Vector256SingleThread <= 0
        ? 2
        : Math.Clamp((int)Math.Round(Vector512SingleThread / (16 * 2.0 * EstimatedClockGhz)), 1, 2);

    /// <summary>Thread scaling actually achieved on the FMA test.</summary>
    public double ThreadScaling =>
        Math.Max(Vector512SingleThread, Vector256SingleThread) is var single && single > 0
            ? VectorAllThreads / single
            : 0;

    /// <summary>Measures the machine.</summary>
    /// <param name="seconds">Roughly how long to spend; the default keeps it under two seconds.</param>
    public static MachineProfile Measure(double seconds = 4.0)
    {
        int threads = Environment.ProcessorCount;
        double slice = seconds / 6;

        // Gated on the ISA, not on Vector512.IsHardwareAccelerated: the runtime's preferred
        // width defaults to 256 even where 512 runs, and the point of measuring both is to find
        // out what that default is costing.
        bool has512 = Avx512F.IsSupported && Avx512BW.IsSupported;

        (double best512, double jitter512) = has512 ? FmaRate(Fma512, slice) : (0, 0);
        (double best256, double jitter256) = Vector256.IsHardwareAccelerated || Avx2.IsSupported
            ? FmaRate(Fma256, slice)
            : (0, 0);

        Func<int, double> widest = has512 ? Fma512 : Fma256;
        double all = FmaRateParallel(widest, slice, threads);

        unsafe
        {
            float* buffer = (float*)NativeMemory.AlignedAlloc((nuint)MemoryBytes, 64);
            try
            {
                for (long offset = 0; offset < MemoryBytes; offset += 1 << 28)
                {
                    new Span<float>((byte*)buffer + offset, (1 << 28) / sizeof(float)).Fill(1f);
                }

                return new MachineProfile
                {
                    Vector512SingleThread = best512,
                    Vector256SingleThread = best256,
                    VectorAllThreads = all,
                    FmaJitter = Math.Max(jitter512, jitter256),
                    L1ReadBandwidth = ReadRate(buffer, 16 * 1024, slice),
                    L2ReadBandwidth = ReadRate(buffer, 512 * 1024, slice),
                    L3ReadBandwidth = ReadRate(buffer, 16 * 1024 * 1024, slice),
                    DramReadBandwidth = ReadRate(buffer, MemoryBytes, slice),
                    DramReadBandwidthAllThreads = ReadRate(buffer, MemoryBytes, slice, threads),
                    Threads = threads,
                    VectorWidth = Vector512.IsHardwareAccelerated ? 512 : Vector256.IsHardwareAccelerated ? 256 : 128,
                    WidestUsableBits = has512 ? 512 : Vector256.IsHardwareAccelerated || Avx2.IsSupported ? 256 : 128,
                    Processor = ProcessorName(),
                    Features = DetectFeatures(),
                };
            }
            finally
            {
                NativeMemory.AlignedFree(buffer);
            }
        }
    }

    /// <summary>Renders the profile as the block that heads a benchmark run.</summary>
    public string Describe()
    {
        var text = new System.Text.StringBuilder();
        text.AppendLine("Machine (measured warm, before loading anything)");
        text.AppendLine($"  {Processor}");
        text.AppendLine($"  {string.Join(' ', Features)}  (* not exposed by .NET)");
        text.AppendLine(
            $"  {Threads} threads, {WidestUsableBits}-bit vectors"
            + (VectorWidth < WidestUsableBits ? $" (runtime prefers {VectorWidth})" : string.Empty)
            + ", "
            + $"{FmaPorts} FMA port{(FmaPorts == 1 ? string.Empty : "s")}, "
            + $"~{EstimatedClockGhz:F2} GHz");
        text.AppendLine(
            $"  FMA        {Vector256SingleThread,7:F1} GF/s @256  {Vector512SingleThread,7:F1} GF/s @512  "
            + $"{VectorAllThreads,7:F1} GF/s all threads (x{ThreadScaling:F2})");
        text.AppendLine(
            $"  Read       L1 {L1ReadBandwidth,6:F1}  L2 {L2ReadBandwidth,6:F1}  L3 {L3ReadBandwidth,6:F1}  "
            + $"DRAM {DramReadBandwidth,6:F1} / {DramReadBandwidthAllThreads:F1} all  (GB/s)");
        text.Append($"  Jitter     {FmaJitter * 100:F1}% across samples");

        if (FmaJitter > 0.05)
        {
            text.Append("  — the machine is busy; treat stage times as an upper bound");
        }

        return text.ToString();
    }

    /// <summary>Best-of-five, plus the spread, so a scheduling hiccup does not become the answer.</summary>
    private static (double Best, double Jitter) FmaRate(Func<int, double> body, double seconds)
    {
        const int Samples = 5;
        double best = 0;
        double worst = double.MaxValue;

        int iterations = Calibrate(body, seconds / Samples);
        body(iterations);

        for (int i = 0; i < Samples; i++)
        {
            double rate = body(iterations);
            best = Math.Max(best, rate);
            worst = Math.Min(worst, rate);
        }

        return (best, best > 0 ? (best - worst) / best : 0);
    }

    /// <summary>Grows the iteration count until one sample takes about the time asked for.</summary>
    private static int Calibrate(Func<int, double> body, double seconds)
    {
        int iterations = 1 << 12;
        for (int attempt = 0; attempt < 24; attempt++)
        {
            var clock = Stopwatch.StartNew();
            body(iterations);
            double elapsed = clock.Elapsed.TotalSeconds;

            if (elapsed >= seconds)
            {
                return iterations;
            }

            // Aim straight at the target rather than doubling, but never shrink and never let a
            // sub-microsecond sample suggest a wild jump.
            double factor = elapsed > 1e-6 ? Math.Min(16, seconds / elapsed) : 16;
            iterations = (int)Math.Min(int.MaxValue / 2, iterations * Math.Max(2, factor));
        }

        return iterations;
    }

    private static double FmaRateParallel(Func<int, double> body, double seconds, int threads)
    {
        int iterations = Calibrate(body, seconds / 5);
        double best = double.MaxValue;
        for (int sample = 0; sample < 6; sample++)
        {
            var clock = Stopwatch.StartNew();
            RunOnEvery(body, iterations, threads);
            best = Math.Min(best, clock.Elapsed.TotalSeconds);
        }

        // Each thread did the same work, so the aggregate rate is that work over the wall clock
        // rather than the sum of the per-thread rates: a thread that was descheduled for half the
        // run would otherwise be reported as if it had been running the whole time.
        return threads * FlopsPerIteration(iterations) / best / 1e9;
    }

    private static void RunOnEvery(Func<int, double> body, int iterations, int threads) =>
        Core.Parallelism.For(threads, _ => body(iterations));

    private static double FlopsPerIteration(int iterations) => (double)iterations * ChainCount * Lanes * 2;

    /// <summary>
    /// Independent accumulator chains, enough to cover the FMA latency at two issues per cycle.
    /// </summary>
    /// <remarks>
    /// Twelve: two ports at four cycles of latency need eight in flight, and a loop with exactly
    /// eight has no slack for its own counter. They have to be named locals rather than an array or a
    /// <c>stackalloc</c> span. The JIT will not enregister an indexed accumulator, so the
    /// indexed form measures store-to-load forwarding and reports about a quarter of the
    /// machine's real FMA rate — which, taken as the ceiling, would make every kernel below look
    /// like it was exceeding the hardware.
    /// </remarks>
    private const int ChainCount = 12;

    private static int Lanes => Vector512.IsHardwareAccelerated ? 16 : 8;

    /// <summary>
    /// One 512-bit FMA chain per accumulator, <c>a = a * m + c</c>, so the loop measures issue
    /// throughput rather than any part of the memory system. The accumulator is an operand of the
    /// product deliberately: the earlier <c>a = x * y + a</c> has a loop-invariant product, and it
    /// reported 4.4 times what the core can do.
    /// </summary>
    /// <remarks>
    /// The accumulators are seeded with different values, which is not cosmetic. Started at zero
    /// they would all hold the same number after every step, the JIT would prove the eight chains
    /// equal, and it emits one <c>vfmadd231ps</c> reusing a single register eight times. The loop
    /// then measures the FMA's four-cycle latency rather than its two-per-cycle throughput and
    /// reports about a fifth of the machine's real rate.
    /// </remarks>
    /// <remarks>
    /// <see cref="MethodImplOptions.AggressiveOptimization"/> is load-bearing. Without it the
    /// method is first jitted at tier 0 and the long loop is escaped through on-stack
    /// replacement, and OSR code keeps the frame's locals where tier 0 put them — on the stack.
    /// The loop head then reloads all eight accumulators from memory and spills them again on
    /// every iteration, so the measurement reports store-forwarding throughput and lands about
    /// six times under the machine's real FMA rate.
    /// </remarks>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static float FmaLoop512(int iterations)
    {
        Vector512<float> m = Vector512.Create(0.9999f);
        Vector512<float> c = Vector512.Create(0.0001f);
        Vector512<float> a0 = Vector512.Create(1f), a1 = Vector512.Create(2f);
        Vector512<float> a2 = Vector512.Create(3f), a3 = Vector512.Create(4f);
        Vector512<float> a4 = Vector512.Create(5f), a5 = Vector512.Create(6f);
        Vector512<float> a6 = Vector512.Create(7f), a7 = Vector512.Create(8f);
        Vector512<float> a8 = Vector512.Create(9f), a9 = Vector512.Create(10f);
        Vector512<float> a10 = Vector512.Create(11f), a11 = Vector512.Create(12f);

        for (int i = 0; i < iterations; i++)
        {
            a0 = Vector512.FusedMultiplyAdd(a0, m, c);
            a1 = Vector512.FusedMultiplyAdd(a1, m, c);
            a2 = Vector512.FusedMultiplyAdd(a2, m, c);
            a3 = Vector512.FusedMultiplyAdd(a3, m, c);
            a4 = Vector512.FusedMultiplyAdd(a4, m, c);
            a5 = Vector512.FusedMultiplyAdd(a5, m, c);
            a6 = Vector512.FusedMultiplyAdd(a6, m, c);
            a7 = Vector512.FusedMultiplyAdd(a7, m, c);
            a8 = Vector512.FusedMultiplyAdd(a8, m, c);
            a9 = Vector512.FusedMultiplyAdd(a9, m, c);
            a10 = Vector512.FusedMultiplyAdd(a10, m, c);
            a11 = Vector512.FusedMultiplyAdd(a11, m, c);
        }

        return Vector512.Sum(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11);
    }

    private static double Fma512(int iterations)
    {
        // Timed out here, not in the loop's own method: vector registers are caller-saved, and a
        // clock call beside the loop leaves every accumulator living in the frame (56 GFLOP/s
        // reported on a 223 GFLOP/s core).
        var clock = Stopwatch.StartNew();
        Consume(FmaLoop512(iterations));
        return (double)iterations * ChainCount * 16 * 2 / clock.Elapsed.TotalSeconds / 1e9;
    }

    /// <summary>The same loop at 256 bits, which is what separates one FMA port from two.</summary>
    /// <inheritdoc cref="Fma512" />
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static float FmaLoop256(int iterations)
    {
        Vector256<float> m = Vector256.Create(0.9999f);
        Vector256<float> c = Vector256.Create(0.0001f);
        Vector256<float> a0 = Vector256.Create(1f), a1 = Vector256.Create(2f);
        Vector256<float> a2 = Vector256.Create(3f), a3 = Vector256.Create(4f);
        Vector256<float> a4 = Vector256.Create(5f), a5 = Vector256.Create(6f);
        Vector256<float> a6 = Vector256.Create(7f), a7 = Vector256.Create(8f);
        Vector256<float> a8 = Vector256.Create(9f), a9 = Vector256.Create(10f);
        Vector256<float> a10 = Vector256.Create(11f), a11 = Vector256.Create(12f);

        for (int i = 0; i < iterations; i++)
        {
            a0 = Vector256.FusedMultiplyAdd(a0, m, c);
            a1 = Vector256.FusedMultiplyAdd(a1, m, c);
            a2 = Vector256.FusedMultiplyAdd(a2, m, c);
            a3 = Vector256.FusedMultiplyAdd(a3, m, c);
            a4 = Vector256.FusedMultiplyAdd(a4, m, c);
            a5 = Vector256.FusedMultiplyAdd(a5, m, c);
            a6 = Vector256.FusedMultiplyAdd(a6, m, c);
            a7 = Vector256.FusedMultiplyAdd(a7, m, c);
            a8 = Vector256.FusedMultiplyAdd(a8, m, c);
            a9 = Vector256.FusedMultiplyAdd(a9, m, c);
            a10 = Vector256.FusedMultiplyAdd(a10, m, c);
            a11 = Vector256.FusedMultiplyAdd(a11, m, c);
        }

        return Vector256.Sum(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11);
    }

    private static double Fma256(int iterations)
    {
        // Timed out here, not in the loop's own method: vector registers are caller-saved, and a
        // clock call beside the loop leaves every accumulator living in the frame (56 GFLOP/s
        // reported on a 223 GFLOP/s core).
        var clock = Stopwatch.StartNew();
        Consume(FmaLoop256(iterations));
        return (double)iterations * ChainCount * 8 * 2 / clock.Elapsed.TotalSeconds / 1e9;
    }

    /// <summary>
    /// Size of the buffer the memory figures stream. Server parts carry last-level caches of
    /// hundreds of megabytes, so anything smaller reports the cache and calls it memory.
    /// </summary>
    private const long MemoryBytes = 1L << 30;

    /// <summary>Best-of-five read bandwidth over an aligned buffer split between threads, GB/s.</summary>
    private static unsafe double ReadRate(float* buffer, long bytes, double seconds, int threads = 1)
    {
        const int Samples = 5;
        long perThread = bytes / threads / sizeof(float) & ~127L;
        int passes = (int)Math.Clamp(seconds / Samples * 5e10 / bytes, 1, 1 << 24);
        double best = 0;

        // The first sample is the warm-up: it faults the pages in and wakes the threads.
        for (int sample = 0; sample <= Samples; sample++)
        {
            var clock = Stopwatch.StartNew();
            if (threads == 1)
            {
                Consume(Read(buffer, perThread, passes));
            }
            else
            {
                ReadParallel(buffer, perThread, passes, threads);
            }

            if (sample > 0)
            {
                best = Math.Max(best, perThread * threads * sizeof(float) * (double)passes / clock.Elapsed.TotalSeconds / 1e9);
            }
        }

        return best;
    }

    private static unsafe void ReadParallel(float* buffer, long perThread, int passes, int threads) =>
        Core.Parallelism.For(threads, index => Consume(Read(buffer + (index * perThread), perThread, passes)));

    /// <summary>Sums the buffer with enough accumulators that the adds are not the limit.</summary>
    /// <inheritdoc cref="Fma512" />
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static unsafe float Read(float* buffer, long length, int passes)
    {
        // Eight chains for the same reason the FMA loop needs twelve: with four, the vector adds
        // form dependency chains shorter than their own latency and the loop reports the add
        // latency rather than the cache's bandwidth.
        Vector512<float> a0 = Vector512.Create(1f), a1 = Vector512.Create(2f);
        Vector512<float> a2 = Vector512.Create(3f), a3 = Vector512.Create(4f);
        Vector512<float> a4 = Vector512.Create(5f), a5 = Vector512.Create(6f);
        Vector512<float> a6 = Vector512.Create(7f), a7 = Vector512.Create(8f);

        for (int pass = 0; pass < passes; pass++)
        {
            for (long i = 0; i <= length - 128; i += 128)
            {
                a0 += Vector512.Load(buffer + i);
                a1 += Vector512.Load(buffer + i + 16);
                a2 += Vector512.Load(buffer + i + 32);
                a3 += Vector512.Load(buffer + i + 48);
                a4 += Vector512.Load(buffer + i + 64);
                a5 += Vector512.Load(buffer + i + 80);
                a6 += Vector512.Load(buffer + i + 96);
                a7 += Vector512.Load(buffer + i + 112);
            }
        }

        return Vector512.Sum(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);
    }

    /// <summary>Where a loop's result goes, so the loop has to run.</summary>
    /// <remarks>
    /// A plain static, for two reasons that were each learned by getting it wrong. A
    /// <c>volatile</c> one is a release barrier, and the JIT answers it by keeping every SIMD
    /// local in the frame across the loop: 159 GFLOP/s measured as 27. And
    /// <c>GC.KeepAlive(value)</c> on a float keeps nothing alive at all — the box is dead, so the
    /// JIT removes it and then the whole loop, and what is left times <c>dec; jne</c>: 223 GFLOP/s
    /// measured as 1465.
    /// </remarks>
    private static float _sink;

    private static void Consume(float value) => _sink = value;
}

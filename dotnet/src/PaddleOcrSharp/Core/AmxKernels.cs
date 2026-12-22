using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace PaddleOcrSharp.Core;

/// <summary>
/// The AMX tile multiply, which .NET has no intrinsics for: machine code assembled from
/// <c>dotnet/tools/amx/kernels.S</c>, placed in executable memory and called through function
/// pointers.
/// </summary>
/// <remarks>
/// <para>
/// One <c>TDPBF16PS</c> does 8,192 multiply-adds on bfloat16 operands every sixteen cycles, sixteen
/// times what the two AVX-512 FMA ports do, and bfloat16 is what the checkpoint already is. Measured
/// from .NET on a Xeon with it: 3,147 GFLOP/s on one thread against 223 for AVX-512.
/// </para>
/// <para>
/// Linux on x64 only. The kernel grants a process the tile registers on request
/// (<c>arch_prctl(ARCH_REQ_XCOMP_PERM)</c>), and the code follows the System V calling convention. The
/// kernels are leaf functions that touch no callee-saved register and release the tiles before they
/// return, so nothing of them is visible to the runtime. They are called as ordinary unmanaged
/// functions, which puts the thread in preemptive mode: a collection does not wait for a kernel, and
/// every operand is pinned for the call. Where any step is refused, <see cref="Available"/> is false
/// and the vector kernels run instead.
/// </para>
/// </remarks>
internal static unsafe partial class AmxKernels
{
    /// <summary>The arguments of every kernel; the layout is <c>kernels.S</c>'s.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct Args
    {
        internal byte* Config;
        internal byte* A0;
        internal byte* A1;
        internal long AStride;
        internal byte* B;
        internal long BGroup;
        internal long BStep;
        internal long Count;
        internal long Steps;
        internal byte* Tail;
        internal float* C;
        internal long CStride;
        internal long Accumulate;
        internal long Prefetch;

        /// <summary>Bytes from one step of A to the next; zero, the default, is taken as 64.</summary>
        internal long AStep;
    }

    /// <summary>Bytes in a tile: sixteen rows of sixty-four.</summary>
    internal const int TileBytes = 1024;

    private static readonly byte* CodeBase = Load();
    private static readonly byte* Configuration = CodeBase is null ? null : CreateConfiguration();

    /// <summary>Whether the kernels can run in this process.</summary>
    /// <remarks>
    /// <c>PADDLEOCR_SHARP_AMX=off</c> turns them off. <see cref="Split"/> says what the other settings do.
    /// </remarks>
    internal static readonly bool Available = CodeBase is not null;

    /// <summary>
    /// Whether an activation is held as the sum of two bfloat16s, the nearest one and the remainder,
    /// rather than as the nearest alone.
    /// </summary>
    /// <remarks>
    /// Two carry about sixteen bits of significand, so a product against the bfloat16 weights agrees
    /// with the float32 kernels' to about their own rounding error. One is what running the model in
    /// its native dtype on a GPU does. <c>PADDLEOCR_SHARP_AMX=bf16</c> selects one.
    /// </remarks>
    internal static readonly bool Split = !Setting("bf16");

    private static bool Setting(string value) => string.Equals(
        Environment.GetEnvironmentVariable("PADDLEOCR_SHARP_AMX"), value, StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Fills every pair of column groups: <c>C[32, 32 · count] (+)= A · B</c>, or 16 columns a group
    /// for the single kernels.
    /// </summary>
    internal static void Bf16(ref Args args, int groups, bool split)
    {
        args.Config = Configuration;
        args.AStep = args.AStep == 0 ? 64 : args.AStep;
        fixed (Args* a = &args)
        {
            if (groups >= 2)
            {
                a->Count = groups / 2;
                ((delegate* unmanaged<Args*, void>)(CodeBase + (split ? Bf16PairSplitOffset : Bf16PairOffset)))(a);
            }

            if ((groups & 1) != 0)
            {
                a->Count = 1;
                ((delegate* unmanaged<Args*, void>)(CodeBase + (split ? Bf16SingleSplitOffset : Bf16SingleOffset)))(a);
            }
        }
    }

    /// <summary>The same product over signed int8 operands, 64 to a step, into int32 sums.</summary>
    internal static void Int8(ref Args args, int groups)
    {
        args.Config = Configuration;
        args.AStep = args.AStep == 0 ? 64 : args.AStep;
        fixed (Args* a = &args)
        {
            if (groups >= 2)
            {
                a->Count = groups / 2;
                ((delegate* unmanaged<Args*, void>)(CodeBase + Int8PairOffset))(a);
            }

            if ((groups & 1) != 0)
            {
                a->Count = 1;
                ((delegate* unmanaged<Args*, void>)(CodeBase + Int8SingleOffset))(a);
            }
        }
    }

    private static byte* Load()
    {
        if (!OperatingSystem.IsLinux()
            || RuntimeInformation.ProcessArchitecture != Architecture.X64
            || !Simd.Use512
            || !Avx512Vbmi.IsSupported
            || Setting("off")
            || !HasInstructions())
        {
            return null;
        }

        const int SysArchPrctl = 158;
        const int RequestPermission = 0x1023;
        const int TileData = 18;
        const int ReadWrite = 3;
        const int ReadExecute = 5;
        const int PrivateAnonymous = 0x22;

        try
        {
            if (Native.Syscall(SysArchPrctl, RequestPermission, TileData) != 0)
            {
                return null;
            }

            // Written first and made executable after, never both at once.
            nuint length = (nuint)((Code.Length + 4095) & ~4095);
            void* memory = Native.Map(null, length, ReadWrite, PrivateAnonymous, -1, 0);
            if (memory is null || memory == (void*)-1)
            {
                return null;
            }

            Code.CopyTo(new Span<byte>(memory, Code.Length));
            return Native.Protect(memory, length, ReadExecute) == 0 ? (byte*)memory : null;
        }
        catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    private static bool HasInstructions()
    {
        if (X86Base.CpuId(0, 0).Eax < 7)
        {
            return false;
        }

        // amx-bf16, amx-tile, amx-int8.
        const int Needed = (1 << 22) | (1 << 24) | (1 << 25);
        return (X86Base.CpuId(7, 0).Edx & Needed) == Needed;
    }

    /// <summary>Palette 1 with all eight tiles sixteen rows by sixty-four bytes.</summary>
    private static byte* CreateConfiguration()
    {
        byte* configuration = (byte*)NativeMemory.AlignedAlloc(64, 64);
        new Span<byte>(configuration, 64).Clear();
        configuration[0] = 1;
        for (int tile = 0; tile < 8; tile++)
        {
            ((ushort*)(configuration + 16))[tile] = 64;
            configuration[48 + tile] = 16;
        }

        return configuration;
    }

    /// <summary>Splits sixteen floats into their nearest bfloat16s and the bfloat16s of what is left.</summary>
    /// <returns>Both in the low halves of their 32-bit lanes.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static (Vector512<uint> High, Vector512<uint> Low) SplitBf16(Vector512<float> value)
    {
        Vector512<uint> high = RoundBf16(value);
        return (high, RoundBf16(value - Vector512.ShiftLeft(high, 16).AsSingle()));
    }

    /// <summary>Nearest bfloat16, ties to even, in the low halves of the 32-bit lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<uint> RoundBf16(Vector512<float> value)
    {
        Vector512<uint> bits = value.AsUInt32();
        Vector512<uint> odd = Vector512.ShiftRightLogical(bits, 16) & Vector512<uint>.One;
        return Vector512.ShiftRightLogical(bits + Vector512.Create(0x7FFFu) + odd, 16);
    }

    /// <summary>Packs two vectors of low halves into one of thirty-two 16-bit lanes, in order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<uint> Narrow(Vector512<uint> first, Vector512<uint> second) => Vector512.Create(
        Avx512F.ConvertToVector256UInt16(first), Avx512F.ConvertToVector256UInt16(second)).AsUInt32();

    /// <summary>Transposes a sixteen by sixteen matrix of 32-bit elements in place.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Transpose(Vector512<uint>* r)
    {
        // Pairs of rows, then pairs of pairs, inside each 128-bit lane; then the lanes themselves.
        Vector512<uint>* t = stackalloc Vector512<uint>[16];
        for (int i = 0; i < 16; i += 4)
        {
            Vector512<ulong> a = Avx512F.UnpackLow(r[i], r[i + 1]).AsUInt64();
            Vector512<ulong> b = Avx512F.UnpackHigh(r[i], r[i + 1]).AsUInt64();
            Vector512<ulong> c = Avx512F.UnpackLow(r[i + 2], r[i + 3]).AsUInt64();
            Vector512<ulong> d = Avx512F.UnpackHigh(r[i + 2], r[i + 3]).AsUInt64();
            t[i] = Avx512F.UnpackLow(a, c).AsUInt32();
            t[i + 1] = Avx512F.UnpackHigh(a, c).AsUInt32();
            t[i + 2] = Avx512F.UnpackLow(b, d).AsUInt32();
            t[i + 3] = Avx512F.UnpackHigh(b, d).AsUInt32();
        }

        for (int i = 0; i < 4; i++)
        {
            Vector512<uint> a = Avx512F.Shuffle4x128(t[i], t[i + 4], 0x88);
            Vector512<uint> b = Avx512F.Shuffle4x128(t[i], t[i + 4], 0xDD);
            Vector512<uint> c = Avx512F.Shuffle4x128(t[i + 8], t[i + 12], 0x88);
            Vector512<uint> d = Avx512F.Shuffle4x128(t[i + 8], t[i + 12], 0xDD);
            r[i] = Avx512F.Shuffle4x128(a, c, 0x88);
            r[i + 8] = Avx512F.Shuffle4x128(a, c, 0xDD);
            r[i + 4] = Avx512F.Shuffle4x128(b, d, 0x88);
            r[i + 12] = Avx512F.Shuffle4x128(b, d, 0xDD);
        }
    }

    private static class Native
    {
        [DllImport("libc", EntryPoint = "syscall")]
        internal static extern long Syscall(long number, long first, long second);

        [DllImport("libc", EntryPoint = "mmap")]
        internal static extern void* Map(void* address, nuint length, int protection, int flags, int file, long offset);

        [DllImport("libc", EntryPoint = "mprotect")]
        internal static extern int Protect(void* address, nuint length, int protection);
    }
}

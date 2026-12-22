using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace PaddleOcrSharp.Core;

/// <summary>
/// A four-bit copy of a weight matrix, for the draft model of speculative decoding: a quarter of the
/// bytes, so four times the steps for the same memory traffic.
/// </summary>
/// <remarks>
/// <para>
/// Plain round-to-nearest with one scale per <see cref="Group"/> weights. That is too coarse to
/// recognise a page with, and does not have to be: everything the draft proposes is checked by the
/// model itself, so a bad guess costs time and never a character.
/// </para>
/// <para>
/// A group is one cache line: the low halves of its bytes are weights 0-63, the high halves 64-127, each
/// stored plus eight. The activations are cut to eight bits, one scale per group too, and the products
/// are integer (<c>vpdpbusd</c>).
/// </para>
/// </remarks>
internal sealed unsafe class Int4Weights
{
    /// <summary>Weights that share a scale.</summary>
    internal const int Group = 128;

    private const int RowsPerItem = 64;

    private readonly byte[] _values;
    private readonly float[] _scales;
    private readonly int _groups;

    internal Int4Weights(WeightMatrix source)
    {
        Rows = source.Rows;
        Cols = source.Cols;
        _groups = Cols / Group;
        _values = GC.AllocateUninitializedArray<byte>(checked((Rows * _groups * 64) + 63), pinned: true);
        _scales = GC.AllocateUninitializedArray<float>(Rows * _groups, pinned: true);
        HugePages.Advise(_values);
        Fill(source);
    }

    internal int Rows { get; }

    internal int Cols { get; }

    /// <summary>Whether this machine has the instruction the kernel is built on.</summary>
    internal static bool Supported => Simd.Use512 && AvxVnni.V512.IsSupported && Avx512BW.IsSupported;

    internal static bool Fits(WeightMatrix matrix) => matrix.Cols % Group == 0;

    private byte* Values => (byte*)(((nint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_values)) + 63) & ~63);

    private float* Scales => (float*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_scales));

    // The lambdas live in their own methods, as everywhere in the GEMM.
    private void Fill(WeightMatrix source) => Parallelism.For((Rows + RowsPerItem - 1) / RowsPerItem, item =>
    {
        using PooledBuffer buffer = TensorPool.Rent(Cols);
        for (int r = item * RowsPerItem; r < Math.Min(Rows, (item + 1) * RowsPerItem); r++)
        {
            source.CopyRow(r, buffer.Span);
            fixed (float* row = buffer.Span)
            {
                for (int g = 0; g < _groups; g++)
                {
                    long at = ((long)r * _groups) + g;
                    Scales[at] = Quantize(row + (g * Group), Values + (at * 64));
                }
            }
        }
    });

    /// <summary>Quantises one group so that its largest weight is exactly minus eight steps.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Quantize(float* weights, byte* target)
    {
        Vector512<float> low = Vector512.Load(weights), high = low;
        for (int i = 16; i < Group; i += 16)
        {
            low = Vector512.Min(low, Vector512.Load(weights + i));
            high = Vector512.Max(high, Vector512.Load(weights + i));
        }

        float smallest = float.MaxValue, largest = float.MinValue;
        for (int i = 0; i < 16; i++)
        {
            smallest = Math.Min(smallest, low[i]);
            largest = Math.Max(largest, high[i]);
        }

        float scale = (-smallest > largest ? smallest : largest) / -8f;
        Vector512<float> inverse = Vector512.Create(scale == 0f ? 0f : 1f / scale);
        Vector512<int> bias = Vector512.Create(8), top = Vector512.Create(15);
        for (int i = 0; i < 64; i += 16)
        {
            Vector512<int> first = Vector512.Min(Avx512F.ConvertToVector512Int32(Vector512.Load(weights + i) * inverse) + bias, top);
            Vector512<int> second = Vector512.Min(Avx512F.ConvertToVector512Int32(Vector512.Load(weights + 64 + i) * inverse) + bias, top);
            Avx512F.ConvertToVector128Byte(first | Vector512.ShiftLeft(second, 4)).Store(target + i);
        }

        return scale;
    }

    /// <summary><c>y = x · Wᵀ</c> for one row of activations and several matrices, in one parallel region.</summary>
    internal static void LinearMany(ReadOnlyMemory<float> x, Gemm.LinearPart[] parts)
    {
        int inner = parts[0].Weight.Cols;
        using PooledBuffer buffer = TensorPool.Rent((inner / 4) + (inner / Group * 2));
        fixed (float* source = x.Span, target = buffer.Span)
        {
            // Pinned for the whole region: the workers read it through this pointer.
            QuantizeActivations(source, inner, target);
            Run(parts, (nint)target, inner);
        }
    }

    private static void Run(Gemm.LinearPart[] parts, nint activations, int inner)
    {
        int items = 0;
        foreach (Gemm.LinearPart part in parts)
        {
            items += Items(part);
        }

        Parallelism.For(items, index =>
        {
            int which = 0;
            while (index >= Items(parts[which]))
            {
                index -= Items(parts[which]);
                which++;
            }

            Int4Weights weights = parts[which].Weight.Int4!;
            int per = RowsPer(weights.Rows);
            int start = index * per;
            fixed (float* y = parts[which].Output.Span)
            {
                weights.Multiply((float*)activations, inner, y, start, Math.Min(weights.Rows, start + per));
            }
        });
    }

    private static int RowsPer(int rows) => Math.Max(RowsPerItem, (rows + 15) / 16);

    private static int Items(Gemm.LinearPart part) => (part.Weight.Rows + RowsPer(part.Weight.Rows) - 1) / RowsPer(part.Weight.Rows);

    /// <summary>
    /// Writes the activations as int8, then per group its scale and the correction for the eight added
    /// to every weight.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeActivations(float* x, int inner, float* target)
    {
        sbyte* q = (sbyte*)target;
        float* scales = target + (inner / 4);
        int groups = inner / Group;
        for (int g = 0; g < groups; g++)
        {
            float* group = x + (g * Group);
            Vector512<float> peaks = default;
            for (int i = 0; i < Group; i += 16)
            {
                peaks = Vector512.Max(peaks, Vector512.Abs(Vector512.Load(group + i)));
            }

            float peak = 0f;
            for (int i = 0; i < 16; i++)
            {
                peak = Math.Max(peak, peaks[i]);
            }

            float scale = peak / 127f;
            Vector512<float> inverse = Vector512.Create(peak == 0f ? 0f : 127f / peak);
            Vector512<int> sum = default;
            for (int i = 0; i < Group; i += 16)
            {
                Vector512<int> value = Avx512F.ConvertToVector512Int32(Vector512.Load(group + i) * inverse);
                sum += value;
                Avx512F.ConvertToVector128SByte(value).Store(q + (g * Group) + i);
            }

            scales[g] = scale;
            scales[groups + g] = -8f * scale * Vector512.Sum(sum);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Multiply(float* activations, int inner, float* y, int from, int to)
    {
        sbyte* x = (sbyte*)activations;
        float* scales = activations + (inner / 4);
        int groups = _groups;
        float* offsets = scales + groups;
        Vector512<byte> mask = Vector512.Create((byte)15);
        byte* w = Values + ((long)from * groups * 64);
        float* s = Scales + ((long)from * groups);
        for (int r = from; r < to; r++)
        {
            Vector512<float> total = default;
            float offset = 0f;
            for (int g = 0; g < groups; g++, w += 64, s++)
            {
                // The weights come from memory in one stream a thread; this stays ahead of it.
                Sse.Prefetch0(w + 1024);
                Vector512<byte> packed = Vector512.Load(w);
                Vector512<int> dot = AvxVnni.V512.MultiplyWideningAndAdd(
                    default, packed & mask, Vector512.Load(x + (g * Group)));
                dot = AvxVnni.V512.MultiplyWideningAndAdd(
                    dot,
                    Vector512.ShiftRightLogical(packed.AsUInt16(), 4).AsByte() & mask,
                    Vector512.Load(x + (g * Group) + 64));
                total = Vector512.FusedMultiplyAdd(
                    Vector512.ConvertToSingle(dot), Vector512.Create(*s * scales[g]), total);
                offset += *s * offsets[g];
            }

            y[r] = Vector512.Sum(total) + offset;
        }
    }
}

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace PaddleOcrSharp.Core;

/// <summary>
/// One attention head on the AMX tiles: scores, softmax and the weighted sum of the values,
/// thirty-two queries at a time.
/// </summary>
/// <remarks>
/// Every operand is held as two bfloat16s, the nearest and the remainder, and a product keeps three of
/// the four terms: the remainders' own product is below float32's rounding. With
/// <see cref="AmxKernels.Split"/> off only the leading term is taken.
/// </remarks>
internal static unsafe class AttentionAmx
{
    /// <summary>Queries per kernel call.</summary>
    internal const int Rows = 32;

    private const int StepWidth = 32;

    internal static bool Available => AmxKernels.Available;

    private static int Steps(int length) => (length + StepWidth - 1) / StepWidth;

    /// <summary>Floats <see cref="PackKeys"/> fills for a head of <paramref name="tokens"/> keys.</summary>
    internal static int KeyLength(int tokens, int dim) => (tokens + 15) / 16 * Steps(dim) * 512;

    /// <summary>Floats <see cref="PackValues"/> fills.</summary>
    internal static int ValueLength(int tokens, int dim) => (dim + 15) / 16 * Steps(tokens) * 512;

    /// <summary>Scratch floats one <see cref="Run"/> needs.</summary>
    internal static int ScratchLength(int tokens, int dim) =>
        (Rows * ScoreStride(tokens) * 2) + (Rows * Steps(dim) * StepWidth) + (Rows * ((dim + 31) & ~31));

    private static int ScoreStride(int tokens) => (tokens + 31) & ~31;

    /// <summary>Packs keys sixteen tokens to a group, pairs of dimensions interleaved.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void PackKeys(float* keys, int stride, int tokens, int dim, float* packed)
    {
        Vector512<uint>* high = stackalloc Vector512<uint>[16];
        Vector512<uint>* low = stackalloc Vector512<uint>[16];
        uint* destination = (uint*)packed;

        for (int token = 0; token < tokens; token += 16)
        {
            for (int d = 0; d < dim; d += StepWidth)
            {
                for (int r = 0; r < 16; r++)
                {
                    if (token + r >= tokens)
                    {
                        high[r] = low[r] = Vector512<uint>.Zero;
                        continue;
                    }

                    (high[r], low[r]) = SplitRow(keys + ((long)(token + r) * stride) + d, Math.Min(StepWidth, dim - d));
                }

                AmxKernels.Transpose(high);
                AmxKernels.Transpose(low);
                for (int r = 0; r < 16; r++)
                {
                    high[r].Store(destination + (r * 16));
                    low[r].Store(destination + 256 + (r * 16));
                }

                destination += 512;
            }
        }
    }

    /// <summary>Packs values sixteen dimensions to a group, pairs of tokens interleaved.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void PackValues(float* values, int stride, int tokens, int dim, float* packed)
    {
        uint* destination = (uint*)packed;
        for (int d = 0; d < dim; d += 16)
        {
            int width = Math.Min(16, dim - d);
            for (int token = 0; token < Steps(tokens) * StepWidth; token += 2)
            {
                Vector512<float> first = token < tokens ? Load(values + ((long)token * stride) + d, width) : Vector512<float>.Zero;
                Vector512<float> second = token + 1 < tokens
                    ? Load(values + ((long)(token + 1) * stride) + d, width)
                    : Vector512<float>.Zero;
                (Vector512<uint> h0, Vector512<uint> l0) = AmxKernels.SplitBf16(first);
                (Vector512<uint> h1, Vector512<uint> l1) = AmxKernels.SplitBf16(second);
                int line = (token >> 1) & 15;
                (h0 | Vector512.ShiftLeft(h1, 16)).Store(destination + (line * 16));
                (l0 | Vector512.ShiftLeft(l1, 16)).Store(destination + 256 + (line * 16));
                if (line == 15)
                {
                    destination += 512;
                }
            }
        }
    }

    /// <summary>
    /// Attends up to <see cref="Rows"/> queries to every key, or, when <paramref name="visible"/> is
    /// positive, query <c>i</c> to the first <c>visible + i</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run(
        float* queries, int queryStride, int rows, int tokens, int dim, float* keys, float* values, float scale,
        int visible, float* output, int outputStride, float* scratch)
    {
        bool split = AmxKernels.Split;
        int scoreStride = ScoreStride(tokens);
        int querySteps = Steps(dim);
        float* scores = scratch;
        ushort* scoreHigh = (ushort*)(scores + (Rows * scoreStride));
        ushort* scoreLow = scoreHigh + (Rows * scoreStride);
        ushort* queryHigh = scoreLow + (Rows * scoreStride);
        ushort* queryLow = queryHigh + (Rows * querySteps * StepWidth);
        float* result = (float*)(queryLow + (Rows * querySteps * StepWidth));
        int resultStride = (dim + 31) & ~31;

        for (int r = 0; r < Rows; r++)
        {
            for (int step = 0; step < querySteps; step++)
            {
                (Vector512<uint> high, Vector512<uint> low) = r < rows
                    ? SplitRow(queries + ((long)r * queryStride) + (step * StepWidth), Math.Min(StepWidth, dim - (step * StepWidth)))
                    : (Vector512<uint>.Zero, Vector512<uint>.Zero);
                high.Store((uint*)(queryHigh + (((r * querySteps) + step) * StepWidth)));
                low.Store((uint*)(queryLow + (((r * querySteps) + step) * StepWidth)));
            }
        }

        Product(
            queryHigh, queryLow, querySteps * StepWidth, querySteps, keys, (tokens + 15) / 16, scores, scoreStride, split);

        for (int r = 0; r < Rows; r++)
        {
            float* row = scores + (r * scoreStride);
            int live = r >= rows ? 0 : visible > 0 ? Math.Min(tokens, visible + r) : tokens;
            if (live > 0)
            {
                Kernels.ScaledSoftmax(new Span<float>(row, live), scale);
            }

            new Span<float>(row + live, scoreStride - live).Clear();
            for (int k = 0; k < scoreStride; k += StepWidth)
            {
                (Vector512<uint> high, Vector512<uint> low) = SplitRow(row + k, StepWidth);
                high.Store((uint*)(scoreHigh + (r * scoreStride) + k));
                low.Store((uint*)(scoreLow + (r * scoreStride) + k));
            }
        }

        Product(scoreHigh, scoreLow, scoreStride, scoreStride / StepWidth, values, (dim + 15) / 16, result, resultStride, split);
        for (int r = 0; r < rows; r++)
        {
            new ReadOnlySpan<float>(result + (r * resultStride), dim)
                .CopyTo(new Span<float>(output + ((long)r * outputStride), dim));
        }
    }

    /// <summary><c>c = (high + low) · (b.high + b.low)</c> without the product of the two lows.</summary>
    private static void Product(
        ushort* high, ushort* low, int stride, int steps, float* b, int groups, float* c, int cStride, bool split)
    {
        var args = new AmxKernels.Args
        {
            A0 = (byte*)high,
            A1 = (byte*)(high + (16 * stride)),
            AStride = stride * sizeof(ushort),
            B = (byte*)b,
            BGroup = steps * 2L * AmxKernels.TileBytes,
            BStep = 2 * AmxKernels.TileBytes,
            Steps = steps,
            C = c,
            CStride = cStride * sizeof(float),
        };
        AmxKernels.Args second = args;
        AmxKernels.Bf16(ref args, groups, split);
        if (split)
        {
            second.A0 = (byte*)low;
            second.A1 = (byte*)(low + (16 * stride));
            second.Accumulate = 1;
            AmxKernels.Bf16(ref second, groups, split: false);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (Vector512<uint> High, Vector512<uint> Low) SplitRow(float* source, int width)
    {
        Vector512<float> first = Load(source, Math.Min(16, width));
        Vector512<float> second = width > 16 ? Load(source + 16, width - 16) : Vector512<float>.Zero;
        (Vector512<uint> h0, Vector512<uint> l0) = AmxKernels.SplitBf16(first);
        (Vector512<uint> h1, Vector512<uint> l1) = AmxKernels.SplitBf16(second);
        return (AmxKernels.Narrow(h0, h1), AmxKernels.Narrow(l0, l1));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Load(float* source, int width)
    {
        if (width == 16)
        {
            return Vector512.Load(source);
        }

        Vector512<float> value = Vector512<float>.Zero;
        new ReadOnlySpan<float>(source, width).CopyTo(new Span<float>(&value, 16));
        return value;
    }
}

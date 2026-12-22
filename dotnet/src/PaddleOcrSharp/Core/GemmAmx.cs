using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace PaddleOcrSharp.Core;

/// <summary><see cref="Gemm.Linear"/> on the AMX tiles, for bfloat16 weights.</summary>
/// <remarks>
/// <para>
/// The tile multiply computes <c>A · B</c> with <c>A</c> in row-major order and <c>B</c> interleaved in
/// pairs. Weights are stored a row per output, so they are <c>A</c> exactly as they lie in the
/// checkpoint and the activations are <c>B</c>: nothing of the weights is copied, widened or packed, and
/// the product comes out transposed, which the store undoes sixteen by sixteen. That is what makes the
/// same kernel serve a 600-row vision block, where the packing is amortised, and a one-row decode
/// step, which has nothing to amortise a weight pack with and only streams them.
/// </para>
/// <para>
/// Not bit-identical to the float32 kernels: the sums are grouped differently and an activation is
/// carried in two bfloat16s (see <see cref="AmxKernels.Split"/>). <c>GemmAmxTests</c> pins how far off it is.
/// </para>
/// </remarks>
internal static unsafe class GemmAmx
{
    /// <summary>bfloat16 values in one row of a tile.</summary>
    private const int StepWidth = 32;

    /// <summary>Weight rows one kernel call covers.</summary>
    private const int BlockCols = 32;

    /// <summary>Activation rows in one packed group.</summary>
    private const int GroupRows = 16;

    /// <summary>How far ahead of itself a decode step prefetches weights that are in tile order.</summary>
    private const int PrefetchTiles = 4;

    /// <summary>Packed activations swept per pass over an item's weights, so that they stay in L2.</summary>
    internal const int ActivationBytes = 640 * 1024;

    /// <summary>Whether a product takes this path.</summary>
    internal static bool Applies(WeightMatrix weight) => AmxKernels.Available && weight.Dtype == DType.BFloat16;

    /// <summary>
    /// Whether a product of this many rows goes to the tiles. A single row does not: it reads every
    /// weight once and is bound by memory, which the vector kernel already streams at the machine's
    /// ceiling (41 GB/s against 31 through tile loads). From two rows on, the tiles do the
    /// further rows for nothing.
    /// </summary>
    internal static bool Applies(int rows, WeightMatrix weight) => rows > 1 && Applies(weight);

    /// <summary>Whether every one of a set of products does.</summary>
    internal static bool AppliesToAll(int rows, Gemm.LinearPart[] parts)
    {
        foreach (Gemm.LinearPart part in parts)
        {
            if (!Applies(rows, part.Weight))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Computes every part's <c>y = x · wᵀ + b</c>.</summary>
    internal static void LinearMany(ReadOnlyMemory<float> x, int rows, int inner, Gemm.LinearPart[] parts)
    {
        bool split = AmxKernels.Split;
        int groups = (rows + GroupRows - 1) / GroupRows;
        int groupBytes = GroupBytes(inner, split);
        using PooledBuffer packed = TensorPool.Rent(checked(groups * (groupBytes / sizeof(float))));
        if (groups == 1)
        {
            PackGroup(x.Span, rows, inner, 0, split, packed.Span);
        }
        else
        {
            PackAll(x, rows, inner, groups, split, packed.Memory);
        }

        long blocks = 0;
        foreach (Gemm.LinearPart part in parts)
        {
            // Here rather than from the workers below, which would each wait for the first to finish.
            part.Weight.Tiles?.Build();
            blocks += (part.Cols + BlockCols - 1) / BlockCols;
        }

        // Few enough blocks to an item that the threads finish together, and that its weights are
        // still in L2 when the next band of activations comes round.
        int width = (int)Math.Clamp(blocks / (Environment.ProcessorCount * 8), 1, 8);
        RunItems(new Plan(parts, width), packed.Memory, groups, rows, inner, split);
    }

    internal static int GroupBytes(int inner, bool split) =>
        (inner + StepWidth - 1) / StepWidth * AmxKernels.TileBytes * (split ? 2 : 1);

    // The lambdas live in their own methods, as everywhere in the GEMM.
    internal static void PackAll(ReadOnlyMemory<float> x, int rows, int inner, int groups, bool split, Memory<float> packed) =>
        Parallelism.For(groups, group => PackGroup(x.Span, rows, inner, group, split, packed.Span));

    private static void RunItems(Plan plan, ReadOnlyMemory<float> packed, int groups, int rows, int inner, bool split) =>
        Parallelism.For(plan.Total, index =>
        {
            (Gemm.LinearPart part, int start, int count) = plan.Locate(index);
            RunItem(packed.Span, groups, rows, inner, split, part, start, count);
        });

    /// <summary>Splits the parts into runs of whole blocks of output columns.</summary>
    private sealed class Plan
    {
        private readonly Gemm.LinearPart[] _parts;
        private readonly int _width;

        internal Plan(Gemm.LinearPart[] parts, int width)
        {
            _parts = parts;
            _width = width * BlockCols;
            foreach (Gemm.LinearPart part in parts)
            {
                Total += Items(part);
            }
        }

        internal int Total { get; }

        private int Items(Gemm.LinearPart part) => (part.Cols + _width - 1) / _width;

        internal (Gemm.LinearPart Part, int Start, int Count) Locate(int index)
        {
            int part = 0;
            while (index >= Items(_parts[part]))
            {
                index -= Items(_parts[part]);
                part++;
            }

            int start = index * _width;
            return (_parts[part], start, Math.Min(_width, _parts[part].Cols - start));
        }
    }

    /// <summary>
    /// Packs sixteen activation rows: per thirty-two columns, one tile of their nearest bfloat16s
    /// and, when splitting, one of the remainders.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackGroup(ReadOnlySpan<float> x, int rows, int inner, int group, bool split, Span<float> packed)
    {
        Vector512<uint>* high = stackalloc Vector512<uint>[16];
        Vector512<uint>* low = stackalloc Vector512<uint>[16];
        float* edge = stackalloc float[StepWidth];

        int first = group * GroupRows;
        int live = Math.Min(GroupRows, rows - first);
        fixed (float* px = x, pp = packed)
        {
            uint* destination = (uint*)((byte*)pp + ((long)group * GroupBytes(inner, split)));
            for (int k = 0; k < inner; k += StepWidth)
            {
                int width = Math.Min(StepWidth, inner - k);
                for (int r = 0; r < GroupRows; r++)
                {
                    if (r >= live)
                    {
                        high[r] = low[r] = Vector512<uint>.Zero;
                        continue;
                    }

                    float* source = px + ((long)(first + r) * inner) + k;
                    if (width < StepWidth)
                    {
                        new Span<float>(edge, StepWidth).Clear();
                        new ReadOnlySpan<float>(source, width).CopyTo(new Span<float>(edge, StepWidth));
                        source = edge;
                    }

                    (Vector512<uint> h0, Vector512<uint> l0) = AmxKernels.SplitBf16(Vector512.Load(source));
                    (Vector512<uint> h1, Vector512<uint> l1) = AmxKernels.SplitBf16(Vector512.Load(source + 16));
                    high[r] = AmxKernels.Narrow(h0, h1);
                    low[r] = AmxKernels.Narrow(l0, l1);
                }

                AmxKernels.Transpose(high);
                for (int r = 0; r < 16; r++)
                {
                    high[r].Store(destination + (r * 16));
                }

                destination += 256;
                if (split)
                {
                    AmxKernels.Transpose(low);
                    for (int r = 0; r < 16; r++)
                    {
                        low[r].Store(destination + (r * 16));
                    }

                    destination += 256;
                }
            }
        }
    }

    private static void RunItem(
        ReadOnlySpan<float> packed, int groups, int rows, int inner, bool split, Gemm.LinearPart part, int start, int count)
    {
        ReadOnlySpan<ushort> weights = part.Weight.BFloat16Values;
        ReadOnlySpan<float> bias = part.Bias.Span;
        int cols = part.Cols;
        int groupBytes = GroupBytes(inner, split);
        int steps = inner / StepWidth;
        int remainder = inner - (steps * StepWidth);
        long rowBytes = (long)inner * sizeof(ushort);

        int band = Math.Max(2, ActivationBytes / groupBytes & ~1);
        band = Math.Min(band, groups);
        int stride = band * GroupRows;
        using PooledBuffer product = TensorPool.Rent(BlockCols * stride);
        byte* tail = stackalloc byte[(2 * AmxKernels.TileBytes) + 64];
        tail = (byte*)(((nint)tail + 63) & ~63);

        // A last block of fewer than thirty-two weight rows is completed with zeros.
        int partial = (start + count) % BlockCols;
        AmxWeightTiles? tiles = part.Weight.Tiles;
        bool pad = partial != 0 && tiles is null;
        using PooledBuffer padded = pad ? TensorPool.Rent(BlockCols * (inner + 1) / 2) : default;
        if (pad)
        {
            Span<ushort> rowsSpan = MemoryMarshal.Cast<float, ushort>(padded.Span);
            rowsSpan.Clear();
            weights.Slice((start + count - partial) * inner, partial * inner).CopyTo(rowsSpan);
        }

        fixed (ushort* pw = weights)
        fixed (float* pp = packed, pc = product.Span, py = part.Output.Span, pb = bias, pr = padded.Span)
        {
            for (int firstGroup = 0; firstGroup < groups; firstGroup += band)
            {
                int bandGroups = Math.Min(band, groups - firstGroup);
                for (int block = start; block < start + count; block += BlockCols)
                {
                    int live = Math.Min(BlockCols, cols - block);
                    byte* a = live == BlockCols ? (byte*)pw + (block * rowBytes) : (byte*)pr;
                    if (remainder != 0 && tiles is null)
                    {
                        for (int r = 0; r < BlockCols; r++)
                        {
                            var line = new Span<byte>(tail + (r * 64), 64);
                            line.Clear();
                            new ReadOnlySpan<byte>(a + (r * rowBytes) + (steps * 64), remainder * 2).CopyTo(line);
                        }
                    }

                    var args = new AmxKernels.Args
                    {
                        A0 = a,
                        A1 = a + (16 * rowBytes),
                        AStride = rowBytes,
                        B = (byte*)pp + ((long)firstGroup * groupBytes),
                        BGroup = groupBytes,
                        BStep = split ? 2 * AmxKernels.TileBytes : AmxKernels.TileBytes,
                        Steps = steps,
                        Tail = remainder != 0 ? tail : null,
                        C = pc,
                        CStride = stride * sizeof(float),

                        // One group is a decode step: the weights stream from memory once, thirty-two
                        // rows at a time, which is more streams than the prefetcher follows.
                        Prefetch = groups == 1 && block + (2 * BlockCols) <= cols ? BlockCols * rowBytes : 0,
                    };
                    if (tiles is not null)
                    {
                        args.A0 = tiles.Block(block / BlockCols);
                        args.A1 = args.A0 + AmxKernels.TileBytes;
                        args.AStride = 64;
                        args.AStep = 2 * AmxKernels.TileBytes;
                        args.Steps = tiles.Steps;
                        args.Tail = null;
                        args.Prefetch = groups == 1 ? PrefetchTiles * AmxKernels.TileBytes : 0;
                    }

                    AmxKernels.Bf16(ref args, bandGroups, split);

                    int row = firstGroup * GroupRows;
                    Store(
                        pc, stride, live, Math.Min(bandGroups * GroupRows, rows - row),
                        py + ((long)row * cols) + block, cols, bias.IsEmpty ? null : pb + block);
                }
            }
        }
    }

    /// <summary>Writes a block of the transposed product back in activation-row order, adding the bias.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Store(float* product, int stride, int cols, int rows, float* y, int yStride, float* bias)
    {
        Vector512<uint>* tile = stackalloc Vector512<uint>[16];
        float* edge = stackalloc float[16];
        for (int c = 0; c < cols; c += 16)
        {
            int width = Math.Min(16, cols - c);
            Vector512<float> offset = Vector512<float>.Zero;
            if (bias is not null)
            {
                if (width == 16)
                {
                    offset = Vector512.Load(bias + c);
                }
                else
                {
                    new Span<float>(edge, 16).Clear();
                    new ReadOnlySpan<float>(bias + c, width).CopyTo(new Span<float>(edge, 16));
                    offset = Vector512.Load(edge);
                }
            }

            for (int m = 0; m < rows; m += 16)
            {
                int height = Math.Min(16, rows - m);
                float* source = product + ((long)c * stride) + m;
                float* destination = y + ((long)m * yStride) + c;

                if (height == 1)
                {
                    for (int i = 0; i < width; i++)
                    {
                        destination[i] = source[(long)i * stride] + offset[i];
                    }

                    continue;
                }

                for (int i = 0; i < 16; i++)
                {
                    tile[i] = Vector512.Load(source + ((long)i * stride)).AsUInt32();
                }

                AmxKernels.Transpose(tile);
                for (int i = 0; i < height; i++)
                {
                    Vector512<float> value = tile[i].AsSingle() + offset;
                    if (width == 16)
                    {
                        value.Store(destination + ((long)i * yStride));
                    }
                    else
                    {
                        new ReadOnlySpan<float>(&value, width).CopyTo(new Span<float>(destination + ((long)i * yStride), width));
                    }
                }
            }
        }
    }
}

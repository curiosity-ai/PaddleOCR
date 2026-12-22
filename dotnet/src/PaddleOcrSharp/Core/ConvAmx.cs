using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace PaddleOcrSharp.Core;

/// <summary>Two-dimensional convolution on the AMX tiles.</summary>
/// <remarks>
/// <para>
/// The input is turned channels-last as it is split into its two bfloat16 halves, once. A pixel's
/// patch is then one contiguous run of channels per tap, so im2col is a handful of copies a pixel and,
/// for a one by one kernel, nothing: the tiles load the input where it lies. Each worker gathers,
/// multiplies and stores its own run of pixels, so there is one parallel region a convolution and
/// nothing but the input and the filters is ever held whole.
/// </para>
/// <para>
/// Both operands are float32 here, so both are split, and the product of the two remainders, which
/// is below float32's rounding, is dropped.
/// </para>
/// </remarks>
internal static unsafe class ConvAmx
{
    private const int Pixels = 32;

    /// <summary>Everything about a convolution that its workers share.</summary>
    internal readonly record struct Shape(
        int Channels, int InHeight, int InWidth, int Filters, int KernelHeight, int KernelWidth, int OutHeight, int OutWidth,
        int StrideY, int StrideX, int DilationY, int DilationX, int PadTop, int PadLeft)
    {
        /// <summary>Channels rounded up to a whole tile row, which is what a tap occupies.</summary>
        internal int Tap => (Channels + 31) & ~31;

        internal int Patch => KernelHeight * KernelWidth * Tap;

        internal int Plane => OutHeight * OutWidth;

        /// <summary>Whether the output pixels are the input pixels, so a patch needs no gathering.</summary>
        internal bool InPlace => KernelHeight == 1 && KernelWidth == 1 && StrideY == 1 && StrideX == 1
            && PadTop == 0 && PadLeft == 0 && OutHeight == InHeight && OutWidth == InWidth;
    }

    /// <summary>Convolves one group of one image; all planes are channels-first.</summary>
    internal static void Run(ReadOnlyMemory<float> input, ReadOnlyMemory<float> filters, Memory<float> output, Shape shape)
    {
        int area = shape.InHeight * shape.InWidth;

        // Two 16-bit halves of each channel's value: as many bytes as the float input.
        using PooledBuffer halves = TensorPool.Rent(area * shape.Tap);
        SplitInput(input, halves.Memory, shape);

        int groups = (shape.Filters + 15) / 16;
        int groupBytes = GemmAmx.GroupBytes(shape.Patch, split: true);
        using PooledBuffer packed = TensorPool.Rent(groups * (groupBytes / sizeof(float)));
        using (PooledBuffer ordered = TensorPool.Rent(shape.Filters * shape.Patch))
        {
            OrderFilters(filters.Span, ordered.Span, shape);
            GemmAmx.PackAll(ordered.Memory, shape.Filters, shape.Patch, groups, split: true, packed.Memory);
        }

        Convolve(halves.Memory, packed.Memory, output, shape, groups, groupBytes);
    }

    /// <summary>Filters from <c>[channel, y, x]</c> to <c>[y, x, channel]</c>, padded like the input.</summary>
    private static void OrderFilters(ReadOnlySpan<float> filters, Span<float> ordered, Shape shape)
    {
        ordered.Clear();
        int taps = shape.KernelHeight * shape.KernelWidth;
        for (int f = 0; f < shape.Filters; f++)
        {
            ReadOnlySpan<float> source = filters.Slice(f * shape.Channels * taps, shape.Channels * taps);
            Span<float> target = ordered.Slice(f * shape.Patch, shape.Patch);
            for (int c = 0; c < shape.Channels; c++)
            {
                for (int tap = 0; tap < taps; tap++)
                {
                    target[(tap * shape.Tap) + c] = source[(c * taps) + tap];
                }
            }
        }
    }

    // The lambdas live in their own methods, as everywhere in the GEMM.
    private static void SplitInput(ReadOnlyMemory<float> input, Memory<float> halves, Shape shape)
    {
        const int Run = 1024;
        int area = shape.InHeight * shape.InWidth;
        Parallelism.For((area + Run - 1) / Run, index =>
        {
            fixed (float* source = input.Span, target = halves.Span)
            {
                SplitPixels(source, (ushort*)target, shape, index * Run, Math.Min(area, (index + 1) * Run));
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SplitPixels(float* input, ushort* halves, Shape shape, int from, int to)
    {
        Vector512<uint>* high = stackalloc Vector512<uint>[16];
        Vector512<uint>* low = stackalloc Vector512<uint>[16];
        float* edge = stackalloc float[16];
        int area = shape.InHeight * shape.InWidth;
        ushort* lows = halves + ((long)area * shape.Tap);

        for (int p = from; p < to; p += 16)
        {
            int live = Math.Min(16, to - p);
            for (int c = 0; c < shape.Tap; c += 16)
            {
                for (int i = 0; i < 16; i++)
                {
                    if (c + i >= shape.Channels)
                    {
                        high[i] = low[i] = Vector512<uint>.Zero;
                        continue;
                    }

                    float* source = input + ((long)(c + i) * area) + p;
                    if (live < 16)
                    {
                        new Span<float>(edge, 16).Clear();
                        new ReadOnlySpan<float>(source, live).CopyTo(new Span<float>(edge, 16));
                        source = edge;
                    }

                    (high[i], low[i]) = AmxKernels.SplitBf16(Vector512.Load(source));
                }

                AmxKernels.Transpose(high);
                AmxKernels.Transpose(low);
                for (int i = 0; i < live; i++)
                {
                    long offset = ((long)(p + i) * shape.Tap) + c;
                    Avx512F.ConvertToVector256UInt16(high[i]).Store(halves + offset);
                    Avx512F.ConvertToVector256UInt16(low[i]).Store(lows + offset);
                }
            }
        }
    }

    private static void Convolve(
        ReadOnlyMemory<float> halves, ReadOnlyMemory<float> packed, Memory<float> output, Shape shape, int groups, int groupBytes)
    {
        // Runs of pixels big enough to amortise re-reading a band of filters, small enough that
        // their patches stay in L2 beside it.
        int run = Math.Clamp((512 << 10) / (shape.Patch * sizeof(float)) / Pixels, 1, 16) * Pixels;
        Parallelism.For((shape.Plane + run - 1) / run, index =>
        {
            int from = index * run;
            int to = Math.Min(shape.Plane, from + run);
            int rows = (to - from + Pixels - 1) / Pixels * Pixels;
            using PooledBuffer patches = TensorPool.Rent(rows * shape.Patch);
            int band = Math.Min(groups, Math.Max(2, GemmAmx.ActivationBytes / groupBytes & ~1));
            using PooledBuffer product = TensorPool.Rent(Pixels * band * 16);

            fixed (float* h = halves.Span, b = packed.Span, y = output.Span, g = patches.Span, c = product.Span)
            {
                ushort* high = (ushort*)h + ((long)from * shape.Tap);
                ushort* low = high + ((long)shape.InHeight * shape.InWidth * shape.Tap);
                if (!shape.InPlace || (to - from) % Pixels != 0)
                {
                    ushort* gathered = (ushort*)g;
                    long half = (long)rows * shape.Patch;
                    Gather((ushort*)h, gathered, half, shape, from, to);
                    high = gathered;
                    low = gathered + half;
                }

                Multiply(high, low, (byte*)b, c, y, shape, from, to, groups, groupBytes, band);
            }
        });
    }

    /// <summary>Copies the patches of a run of output pixels, zero where a tap falls outside the image.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Gather(ushort* halves, ushort* patches, long half, Shape shape, int from, int to)
    {
        long inputHalf = (long)shape.InHeight * shape.InWidth * shape.Tap;
        int bytes = shape.Tap * sizeof(ushort);
        for (int p = from; p < to; p++)
        {
            int oy = p / shape.OutWidth;
            int ox = p - (oy * shape.OutWidth);
            ushort* target = patches + ((long)(p - from) * shape.Patch);
            for (int ky = 0; ky < shape.KernelHeight; ky++)
            {
                int iy = (oy * shape.StrideY) - shape.PadTop + (ky * shape.DilationY);
                for (int kx = 0; kx < shape.KernelWidth; kx++, target += shape.Tap)
                {
                    int ix = (ox * shape.StrideX) - shape.PadLeft + (kx * shape.DilationX);
                    if ((uint)iy < (uint)shape.InHeight && (uint)ix < (uint)shape.InWidth)
                    {
                        ushort* source = halves + ((((long)iy * shape.InWidth) + ix) * shape.Tap);
                        Unsafe.CopyBlockUnaligned(target, source, (uint)bytes);
                        Unsafe.CopyBlockUnaligned(target + half, source + inputHalf, (uint)bytes);
                    }
                    else
                    {
                        Unsafe.InitBlockUnaligned(target, 0, (uint)bytes);
                        Unsafe.InitBlockUnaligned(target + half, 0, (uint)bytes);
                    }
                }
            }
        }

        int live = to - from;
        int padded = (live + Pixels - 1) / Pixels * Pixels;
        for (int p = live; p < padded; p++)
        {
            Unsafe.InitBlockUnaligned(patches + ((long)p * shape.Patch), 0, (uint)(shape.Patch * sizeof(ushort)));
            Unsafe.InitBlockUnaligned(patches + half + ((long)p * shape.Patch), 0, (uint)(shape.Patch * sizeof(ushort)));
        }
    }

    private static void Multiply(
        ushort* high, ushort* low, byte* packed, float* product, float* output, Shape shape,
        int from, int to, int groups, int groupBytes, int band)
    {
        int stride = band * 16;
        for (int firstGroup = 0; firstGroup < groups; firstGroup += band)
        {
            int bandGroups = Math.Min(band, groups - firstGroup);
            for (int p = from; p < to; p += Pixels)
            {
                long offset = (long)(p - from) * shape.Patch;
                var args = new AmxKernels.Args
                {
                    A0 = (byte*)(high + offset),
                    A1 = (byte*)(high + offset + (16L * shape.Patch)),
                    AStride = shape.Patch * sizeof(ushort),
                    B = packed + ((long)firstGroup * groupBytes),
                    BGroup = groupBytes,
                    BStep = 2 * AmxKernels.TileBytes,
                    Steps = shape.Patch / 32,
                    C = product,
                    CStride = stride * sizeof(float),
                };
                AmxKernels.Args second = args;
                AmxKernels.Bf16(ref args, bandGroups, split: true);

                second.A0 = (byte*)(low + offset);
                second.A1 = (byte*)(low + offset + (16L * shape.Patch));
                second.Accumulate = 1;
                AmxKernels.Bf16(ref second, bandGroups, split: false);

                int filter = firstGroup * 16;
                GemmAmx.Store(
                    product, stride, Math.Min(Pixels, to - p), Math.Min(bandGroups * 16, shape.Filters - filter),
                    output + ((long)filter * shape.Plane) + p, shape.Plane, null);
            }
        }
    }
}

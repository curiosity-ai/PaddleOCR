using System.Runtime.InteropServices;
using PaddleOcrSharp.Core;

namespace PaddleOcrSharp.Tests.Core;

/// <summary>
/// Checks the AMX form of <see cref="Gemm.Linear"/> against a float64 reference: like the
/// outer-product form it is not bit-identical to the dot form, so what is pinned is its accuracy.
/// </summary>
public class GemmAmxTests
{
    private static float[] Random(int count, int seed, double scale = 1)
    {
        var random = new Random(seed);
        float[] values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = (float)(((random.NextDouble() * 2) - 1) * scale);
        }

        return values;
    }

    [Theory]
    [InlineData(1, 1024, 256)]
    [InlineData(1, 1024, 40)]
    [InlineData(5, 3072, 33)]
    [InlineData(16, 1024, 64)]
    [InlineData(17, 1152, 70)]
    [InlineData(33, 588, 116)]
    [InlineData(48, 45, 31)]
    [InlineData(100, 27, 32)]
    [InlineData(600, 4304, 48)]
    [InlineData(701, 1152, 104)]
    public void MatchesAFloat64Reference(int rows, int inner, int cols)
    {
        Assert.SkipUnless(AmxKernels.Available, "This process cannot use AMX.");

        float[] x = Random(rows * inner, seed: rows);
        float[] bias = Random(cols, seed: 7);
        ushort[] raw = [.. Random(cols * inner, seed: cols, scale: 0.05)
            .Select(value => (ushort)(BitConverter.SingleToUInt32Bits(value) >> 16))];
        float[] w = [.. raw.Select(bits => BitConverter.UInt32BitsToSingle((uint)bits << 16))];
        WeightMatrix weight = WeightMatrix.Create(
            MemoryMarshal.AsBytes<ushort>(raw).ToArray(), DType.BFloat16, cols, inner);

        // Two parts at once, one with a bias, which is how the projections call it; and a guard
        // past each output, because the store works in whole tiles.
        float[] y = new float[(rows * cols) + 16];
        float[] plain = new float[(rows * cols) + 16];
        y.AsSpan(rows * cols).Fill(42f);
        plain.AsSpan(rows * cols).Fill(42f);
        GemmAmx.LinearMany(
            x, rows, inner, [new Gemm.LinearPart(weight, bias, y), new Gemm.LinearPart(weight, default, plain)]);

        // Weights copied into tile order are the same arithmetic in the same order.
        float[] tiled = new float[(rows * cols) + 16];
        tiled.AsSpan(rows * cols).Fill(42f);
        GemmAmx.LinearMany(x, rows, inner, [new Gemm.LinearPart(weight.WithTiles(), bias, tiled)]);
        Assert.Equal(y, tiled);

        for (int m = 0; m < rows; m++)
        {
            for (int n = 0; n < cols; n++)
            {
                double exact = 0, magnitude = 0;
                for (int k = 0; k < inner; k++)
                {
                    double term = (double)x[(m * inner) + k] * w[(n * inner) + k];
                    exact += term;
                    magnitude += Math.Abs(term);
                }

                double relative = AmxKernels.Split ? 1.2e-7 * Math.Max(128, Math.Sqrt(inner)) : 1.0 / 256;
                double tolerance = ((magnitude + 1) * relative) + 1e-6;
                Assert.Equal(exact, plain[(m * cols) + n], tolerance);
                Assert.Equal(exact + bias[n], y[(m * cols) + n], tolerance);
            }
        }

        Assert.All(y.AsSpan(rows * cols).ToArray(), value => Assert.Equal(42f, value));
        Assert.All(plain.AsSpan(rows * cols).ToArray(), value => Assert.Equal(42f, value));
    }

    [Theory]
    [InlineData(32, 0)]
    [InlineData(70, 0)]
    [InlineData(70, 13)]
    public void CausalAttentionMatchesAFloat64Reference(int tokens, int past)
    {
        Assert.SkipUnless(AmxKernels.Available, "This process cannot use AMX.");

        const int Dim = 40;
        int visible = past + tokens;
        float[] q = Random(tokens * Dim, 1), k = Random(visible * Dim, 2), v = Random(visible * Dim, 3);
        float[] output = new float[tokens * Dim];
        unsafe
        {
            using PooledBuffer keys = TensorPool.Rent(AttentionAmx.KeyLength(visible, Dim));
            using PooledBuffer values = TensorPool.Rent(AttentionAmx.ValueLength(visible, Dim));
            using PooledBuffer scratch = TensorPool.Rent(AttentionAmx.ScratchLength(visible, Dim));
            fixed (float* pq = q, pk = k, pv = v, po = output, kk = keys.Span, vv = values.Span, ss = scratch.Span)
            {
                AttentionAmx.PackKeys(pk, Dim, visible, Dim, kk);
                AttentionAmx.PackValues(pv, Dim, visible, Dim, vv);
                for (int start = 0; start < tokens; start += AttentionAmx.Rows)
                {
                    AttentionAmx.Run(
                        pq + (start * Dim), Dim, Math.Min(AttentionAmx.Rows, tokens - start), visible, Dim,
                        kk, vv, 0.5f, past + start + 1, po + (start * Dim), Dim, ss);
                }
            }
        }

        for (int t = 0; t < tokens; t++)
        {
            int limit = past + t + 1;
            double[] weights = [.. Enumerable.Range(0, limit).Select(j =>
                Math.Exp(0.5 * Enumerable.Range(0, Dim).Sum(d => (double)q[(t * Dim) + d] * k[(j * Dim) + d])))];
            double total = weights.Sum();
            for (int d = 0; d < Dim; d++)
            {
                double expected = Enumerable.Range(0, limit).Sum(j => weights[j] * v[(j * Dim) + d]) / total;
                // A bfloat16 and its remainder are within 2^-18 of a value up to one, at each of the
                // two factors of each product; the dropped product of the remainders is of that order too.
                Assert.Equal(expected, output[(t * Dim) + d], AmxKernels.Split ? 1.0 / (1 << 16) : 2e-2);
            }
        }
    }

    [Theory]
    [InlineData(3, 20, 3, 2, 1, 1, 41, 37)]
    [InlineData(32, 33, 3, 1, 1, 1, 17, 19)]
    [InlineData(48, 16, 1, 1, 0, 1, 16, 14)]
    [InlineData(5, 7, 1, 1, 0, 1, 9, 5)]
    [InlineData(5, 40, 1, 2, 0, 1, 9, 6)]
    [InlineData(33, 8, 5, 1, 2, 1, 6, 50)]
    [InlineData(7, 17, 3, 1, 2, 2, 12, 11)]
    [InlineData(256, 300, 1, 1, 0, 1, 7, 9)]
    public void ConvolutionMatchesAFloat64Reference(
        int channels, int filters, int kernel, int stride, int pad, int dilation, int height, int width)
    {
        Assert.SkipUnless(AmxKernels.Available, "This process cannot use AMX.");

        int outHeight = ((height + (2 * pad) - (dilation * (kernel - 1)) - 1) / stride) + 1;
        int outWidth = ((width + (2 * pad) - (dilation * (kernel - 1)) - 1) / stride) + 1;
        float[] x = Random(channels * height * width, 1);
        float[] w = Random(filters * channels * kernel * kernel, 2);
        float[] y = new float[(filters * outHeight * outWidth) + 32];
        y.AsSpan().Fill(42f);
        ConvAmx.Run(x, w, y, new ConvAmx.Shape(
            channels, height, width, filters, kernel, kernel, outHeight, outWidth, stride, stride, dilation, dilation, pad, pad));

        for (int f = 0; f < filters; f++)
        {
            for (int p = 0; p < outHeight * outWidth; p++)
            {
                double exact = 0, magnitude = 0;
                for (int c = 0; c < channels; c++)
                {
                    for (int tap = 0; tap < kernel * kernel; tap++)
                    {
                        int iy = (p / outWidth * stride) - pad + (tap / kernel * dilation);
                        int ix = (p % outWidth * stride) - pad + (tap % kernel * dilation);
                        if ((uint)iy < (uint)height && (uint)ix < (uint)width)
                        {
                            double term = (double)x[(((c * height) + iy) * width) + ix]
                                * w[(((f * channels) + c) * kernel * kernel) + tap];
                            exact += term;
                            magnitude += Math.Abs(term);
                        }
                    }
                }

                Assert.Equal(exact, y[(f * outHeight * outWidth) + p], ((magnitude + 1) / (1 << 16)) + 1e-6);
            }
        }

        Assert.All(y.AsSpan(filters * outHeight * outWidth).ToArray(), value => Assert.Equal(42f, value));
    }
}

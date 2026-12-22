using System.Runtime.InteropServices;
using PaddleOcrSharp.Core;

namespace PaddleOcrSharp.Tests.Core;

/// <summary>The kernels a decode step is made of: grouped attention, the four-bit product and the rotation.</summary>
public class StepKernelTests
{
    private static float[] Random(int count, int seed)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => (float)((random.NextDouble() * 2) - 1))];
    }

    [Theory]
    [InlineData(1)]
    [InlineData(15)]
    [InlineData(40)]
    [InlineData(513)]
    public unsafe void StepAttentionMatchesAFloat64Reference(int visible)
    {
        const int Dim = 128, Stride = 256, Heads = StepAttention.Heads;
        Assert.SkipUnless(StepAttention.Applies(Dim, 8), "Needs 512-bit vectors.");

        float[] q = Random(Heads * Dim, 1), k = Random(visible * Stride, 2), v = Random(visible * Stride, 3);
        float[] output = new float[Heads * Dim];
        fixed (float* pq = q, pk = k, pv = v, po = output)
        {
            // The second key/value head of the pair, as the decoder lays them out.
            StepAttention.Run(pq, pk + Dim, pv + Dim, Stride, visible, Dim, 0.3f, po);
        }

        for (int h = 0; h < Heads; h++)
        {
            double[] weights = [.. Enumerable.Range(0, visible).Select(j => Math.Exp(
                0.3f * Enumerable.Range(0, Dim).Sum(d => (double)q[(h * Dim) + d] * k[(j * Stride) + Dim + d])))];
            double total = weights.Sum();
            for (int d = 0; d < Dim; d++)
            {
                double expected = Enumerable.Range(0, visible).Sum(j => weights[j] * v[(j * Stride) + Dim + d]) / total;
                Assert.Equal(expected, output[(h * Dim) + d], 2e-6);
            }
        }
    }

    [Fact]
    public void FourBitProductIsCloseToTheExactOne()
    {
        Assert.SkipUnless(Int4Weights.Supported, "Needs 512-bit VNNI.");

        const int Rows = 200, Cols = 1024;
        float[] x = Random(Cols, 1), w = Random(Rows * Cols, 2);
        WeightMatrix exact = WeightMatrix.Create(MemoryMarshal.AsBytes<float>(w).ToArray(), DType.Float32, Rows, Cols);
        float[] y = new float[Rows];
        Gemm.Linear(x, 1, Cols, exact.WithInt4(), default, y, Rows);

        double error = 0, energy = 0;
        for (int r = 0; r < Rows; r++)
        {
            double expected = Enumerable.Range(0, Cols).Sum(c => (double)x[c] * w[(r * Cols) + c]);
            error += Math.Pow(expected - y[r], 2);
            energy += Math.Pow(expected, 2);
        }

        // Steps of an eighth of the peak on uniform weights: 7% of a weight's own deviation.
        Assert.InRange(Math.Sqrt(error / energy), 0, 0.1);
    }

    [Theory]
    [InlineData(36)]
    [InlineData(64)]
    [InlineData(7)]
    public void RotationIsBitIdenticalToTheScalarForm(int half)
    {
        float[] row = Random(2 * half, 1), cos = Random(2 * half, 2), sin = Random(2 * half, 3);
        float[] actual = [.. row];
        Kernels.Rotate(actual.AsSpan(0, half), actual.AsSpan(half), cos, sin, cos.AsSpan(half), sin.AsSpan(half));
        for (int i = 0; i < half; i++)
        {
            float low = row[i], high = row[half + i];
            float a = low * cos[i], b = high * sin[i], c = high * cos[half + i], d = low * sin[half + i];
            Assert.Equal(a - b, actual[i]);
            Assert.Equal(c + d, actual[half + i]);
        }
    }
}

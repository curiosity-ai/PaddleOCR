using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace PaddleOcrSharp.Core;

/// <summary>
/// Attention of a few query heads over one key/value head of the cache, for a decode step.
/// </summary>
/// <remarks>
/// Between one step and the next the weights push the cache out of L2, so a step reads the history from
/// further away, and the eight query heads that share a key/value head each read it again when they
/// are taken one at a time. Taking <see cref="Heads"/> together reads it once for all of them.
/// </remarks>
internal static unsafe class StepAttention
{
    /// <summary>Query heads per call.</summary>
    internal const int Heads = 4;

    /// <summary>Whether this machine and this head width can use the kernel.</summary>
    internal static bool Applies(int headDim, int headsPerKey) =>
        Simd.Use512 && headDim % 64 == 0 && headsPerKey % Heads == 0;

    /// <summary>Attends <see cref="Heads"/> consecutive heads of one query row to the first positions of a cache.</summary>
    /// <param name="queries">The heads' queries, one after another.</param>
    /// <param name="keys">The key head at position zero.</param>
    /// <param name="values">The value head at position zero.</param>
    /// <param name="stride">Floats from one position to the next in both.</param>
    /// <param name="visible">Positions to attend to.</param>
    /// <param name="dim">Head width, a multiple of sixty-four.</param>
    /// <param name="scale">Factor on the scores.</param>
    /// <param name="output">Receives the heads' outputs, one after another.</param>
    [SkipLocalsInit]
    internal static void Run(
        float* queries, float* keys, float* values, int stride, int visible, int dim, float scale, float* output)
    {
        int scoreStride = (visible + 15) & ~15;
        using PooledBuffer scoreBuffer = TensorPool.Rent(Heads * scoreStride);
        fixed (float* scores = scoreBuffer.Span)
        {
            Score(queries, keys, stride, visible, dim, scores, scoreStride);
            for (int head = 0; head < Heads; head++)
            {
                Kernels.ScaledSoftmax(new Span<float>(scores + (head * scoreStride), visible), scale);
            }

            for (int d = 0; d < dim; d += 64)
            {
                Weigh(scores, scoreStride, values + d, stride, visible, output + d, dim);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Score(float* q, float* keys, int stride, int visible, int dim, float* scores, int scoreStride)
    {
        float* q1 = q + dim, q2 = q1 + dim, q3 = q2 + dim;
        for (int j = 0; j < visible; j++)
        {
            float* k = keys + ((long)j * stride);
            Vector512<float> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector512<float> b0 = default, b1 = default, b2 = default, b3 = default;
            for (int d = 0; d < dim; d += 32)
            {
                Vector512<float> x = Vector512.Load(k + d);
                Vector512<float> y = Vector512.Load(k + d + 16);
                a0 = Vector512.FusedMultiplyAdd(x, Vector512.Load(q + d), a0);
                a1 = Vector512.FusedMultiplyAdd(x, Vector512.Load(q1 + d), a1);
                a2 = Vector512.FusedMultiplyAdd(x, Vector512.Load(q2 + d), a2);
                a3 = Vector512.FusedMultiplyAdd(x, Vector512.Load(q3 + d), a3);
                b0 = Vector512.FusedMultiplyAdd(y, Vector512.Load(q + d + 16), b0);
                b1 = Vector512.FusedMultiplyAdd(y, Vector512.Load(q1 + d + 16), b1);
                b2 = Vector512.FusedMultiplyAdd(y, Vector512.Load(q2 + d + 16), b2);
                b3 = Vector512.FusedMultiplyAdd(y, Vector512.Load(q3 + d + 16), b3);
            }

            scores[j] = Vector512.Sum(a0 + b0);
            scores[scoreStride + j] = Vector512.Sum(a1 + b1);
            scores[(2 * scoreStride) + j] = Vector512.Sum(a2 + b2);
            scores[(3 * scoreStride) + j] = Vector512.Sum(a3 + b3);
        }
    }

    /// <summary>Sixty-four columns of the weighted sum, all four heads' accumulators in registers.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Weigh(float* scores, int scoreStride, float* values, int stride, int visible, float* output, int dim)
    {
        float* s1 = scores + scoreStride, s2 = s1 + scoreStride, s3 = s2 + scoreStride;
        Vector512<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector512<float> b0 = default, b1 = default, b2 = default, b3 = default;
        Vector512<float> c0 = default, c1 = default, c2 = default, c3 = default;
        Vector512<float> d0 = default, d1 = default, d2 = default, d3 = default;
        for (int j = 0; j < visible; j++)
        {
            float* v = values + ((long)j * stride);
            Vector512<float> v0 = Vector512.Load(v), v1 = Vector512.Load(v + 16);
            Vector512<float> v2 = Vector512.Load(v + 32), v3 = Vector512.Load(v + 48);
            Vector512<float> w = Vector512.Create(scores[j]);
            a0 = Vector512.FusedMultiplyAdd(w, v0, a0);
            a1 = Vector512.FusedMultiplyAdd(w, v1, a1);
            a2 = Vector512.FusedMultiplyAdd(w, v2, a2);
            a3 = Vector512.FusedMultiplyAdd(w, v3, a3);
            w = Vector512.Create(s1[j]);
            b0 = Vector512.FusedMultiplyAdd(w, v0, b0);
            b1 = Vector512.FusedMultiplyAdd(w, v1, b1);
            b2 = Vector512.FusedMultiplyAdd(w, v2, b2);
            b3 = Vector512.FusedMultiplyAdd(w, v3, b3);
            w = Vector512.Create(s2[j]);
            c0 = Vector512.FusedMultiplyAdd(w, v0, c0);
            c1 = Vector512.FusedMultiplyAdd(w, v1, c1);
            c2 = Vector512.FusedMultiplyAdd(w, v2, c2);
            c3 = Vector512.FusedMultiplyAdd(w, v3, c3);
            w = Vector512.Create(s3[j]);
            d0 = Vector512.FusedMultiplyAdd(w, v0, d0);
            d1 = Vector512.FusedMultiplyAdd(w, v1, d1);
            d2 = Vector512.FusedMultiplyAdd(w, v2, d2);
            d3 = Vector512.FusedMultiplyAdd(w, v3, d3);
        }

        Store(output, a0, a1, a2, a3);
        Store(output + dim, b0, b1, b2, b3);
        Store(output + (2 * dim), c0, c1, c2, c3);
        Store(output + (3 * dim), d0, d1, d2, d3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(float* target, Vector512<float> a, Vector512<float> b, Vector512<float> c, Vector512<float> d)
    {
        a.Store(target);
        b.Store(target + 16);
        c.Store(target + 32);
        d.Store(target + 48);
    }
}

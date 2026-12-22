using System.Diagnostics;
using PaddleOcrSharp.Core;

namespace PaddleOcrSharp.Models.Vision;

/// <summary>
/// Scaled dot-product attention over a single packed sequence, laid out per head.
/// </summary>
/// <remarks>
/// Scores are materialised a block of query rows at a time, so a long sequence never needs a
/// full <c>[tokens, tokens]</c> matrix — a 5120-patch page would be 100 MB per head — while the
/// block still gives the keys and values enough reuse to stay in cache across it. A row at a
/// time streamed the whole key matrix past for every single query. Work is split across heads.
/// </remarks>
public static class Attention
{
    /// <summary>
    /// Computes <c>softmax(Q · Kᵀ · scale) · V</c> for every head.
    /// </summary>
    /// <param name="queries">Queries as <c>[heads][tokens][headDim]</c>.</param>
    /// <param name="keys">Keys, same layout.</param>
    /// <param name="values">Values, <c>[heads][tokens][rowStride]</c>.</param>
    /// <param name="output">Receives the result, <c>[heads][tokens][rowStride]</c>.</param>
    /// <param name="heads">Number of heads.</param>
    /// <param name="tokens">Sequence length.</param>
    /// <param name="headDim">Width of one head.</param>
    /// <param name="scale">Softmax scale, normally <c>1 / sqrt(headDim)</c>.</param>
    /// <param name="rowStride">
    /// Floats per token in <paramref name="values"/> and <paramref name="output"/>, at least
    /// <paramref name="headDim"/>; a multiple of sixteen keeps every row on a cache line.
    /// </param>
    /// <param name="profile">
    /// Receives the parts' cost when supplied. Attention runs a thread per head, so nothing
    /// outside it can attribute its time; each thread accumulates its own and they are summed.
    /// </param>
    public static void Bidirectional(
        ReadOnlyMemory<float> queries,
        ReadOnlyMemory<float> keys,
        ReadOnlyMemory<float> values,
        Memory<float> output,
        int heads,
        int tokens,
        int headDim,
        float scale,
        int rowStride,
        StageProfile? profile = null)
    {
        if (AttentionAmx.Available)
        {
            BidirectionalAmx(queries, keys, values, output, heads, tokens, headDim, scale, rowStride);
            return;
        }

        BidirectionalVector(queries, keys, values, output, heads, tokens, headDim, scale, rowStride, profile);
    }

    // Apart from the method above for the usual reason: a method that contains a lambda allocates
    // its display class on entry, whichever branch runs.
    private static unsafe void BidirectionalAmx(
        ReadOnlyMemory<float> queries,
        ReadOnlyMemory<float> keys,
        ReadOnlyMemory<float> values,
        Memory<float> output,
        int heads,
        int tokens,
        int headDim,
        float scale,
        int rowStride) => Parallelism.For(heads, head =>
    {
        using PooledBuffer packedKeys = TensorPool.Rent(AttentionAmx.KeyLength(tokens, headDim));
        using PooledBuffer packedValues = TensorPool.Rent(AttentionAmx.ValueLength(tokens, headDim));
        using PooledBuffer scratch = TensorPool.Rent(AttentionAmx.ScratchLength(tokens, headDim));
        fixed (float* q = queries.Span[(head * tokens * headDim)..], k = keys.Span[(head * tokens * headDim)..])
        fixed (float* v = values.Span[(head * tokens * rowStride)..], o = output.Span[(head * tokens * rowStride)..])
        fixed (float* pk = packedKeys.Span, pv = packedValues.Span, ps = scratch.Span)
        {
            AttentionAmx.PackKeys(k, headDim, tokens, headDim, pk);
            AttentionAmx.PackValues(v, rowStride, tokens, headDim, pv);
            for (int start = 0; start < tokens; start += AttentionAmx.Rows)
            {
                AttentionAmx.Run(
                    q + ((long)start * headDim), headDim, Math.Min(AttentionAmx.Rows, tokens - start), tokens, headDim,
                    pk, pv, scale, visible: 0, o + ((long)start * rowStride), rowStride, ps);
            }
        }
    });

    private static void BidirectionalVector(
        ReadOnlyMemory<float> queries,
        ReadOnlyMemory<float> keys,
        ReadOnlyMemory<float> values,
        Memory<float> output,
        int heads,
        int tokens,
        int headDim,
        float scale,
        int rowStride,
        StageProfile? profile)
    {
        // Wide enough that a block amortises the key and value traffic — every block streams the
        // whole of a head's keys and values, so the rows per block divide that traffic — and narrow
        // enough that the scores stay inside L2: 128 x 5120 floats is 2.5 MB at the largest page
        // we accept. Measured from 8 to 512 rows at 4900 patches: 8 is 17% slower than 16, and
        // everything from 128 up is within noise of each other at about 23% faster.
        const int Block = 128;

        long transposeTicks = 0, scoreTicks = 0, softmaxTicks = 0, valueTicks = 0;

        // Every row the kernels read or write as a vector starts on a cache line: the transposed
        // keys and the score rows are padded to a multiple of sixteen floats, and the values and
        // the output keep `rowStride` floats per token (80 for a head width of 72, which is five
        // lines where 72 floats is four and a half). A 512-bit load that straddles two lines costs
        // two, and these kernels issue nothing else. Padding moves data and changes no arithmetic.
        int keyStride = (tokens + 15) & ~15;

        Parallelism.For(heads, head =>
        {
            int headOffset = head * tokens * headDim;
            int paddedOffset = head * tokens * rowStride;

            ReadOnlyMemory<float> k = keys.Slice(headOffset, tokens * headDim);
            ReadOnlyMemory<float> v = values.Slice(paddedOffset, tokens * rowStride);

            using PooledBuffer buffer = TensorPool.Rent(Block * keyStride);
            Memory<float> scores = buffer.Memory;

            // One transpose of this head's keys serves every row-block below, of which there are
            // `tokens / Block`. See AttentionKernels for why the score product wants them this
            // way round.
            using PooledBuffer keysT = TensorPool.Rent(AttentionKernels.KeyBufferLength(tokens, headDim));
            long mark = Stopwatch.GetTimestamp();
            AttentionKernels.TransposeHead(k.Span, tokens, headDim, keysT.Span);
            long transpose = Stopwatch.GetTimestamp() - mark;
            long score = 0, soft = 0, value = 0;

            for (int start = 0; start < tokens; start += Block)
            {
                int rows = Math.Min(Block, tokens - start);
                Memory<float> block = scores[..(rows * keyStride)];

                mark = Stopwatch.GetTimestamp();
                AttentionKernels.Scores(
                    queries.Span.Slice(headOffset + (start * headDim), rows * headDim),
                    rows,
                    headDim,
                    keysT.Span,
                    tokens,
                    block.Span,
                    keyStride);
                score += Stopwatch.GetTimestamp() - mark;

                mark = Stopwatch.GetTimestamp();
                Span<float> rowsSpan = block.Span;
                for (int row = 0; row < rows; row++)
                {
                    Kernels.ScaledSoftmax(rowsSpan.Slice(row * keyStride, tokens), scale);
                }

                soft += Stopwatch.GetTimestamp() - mark;
                mark = Stopwatch.GetTimestamp();

                AttentionKernels.Values(
                    block.Span,
                    keyStride,
                    rows,
                    tokens,
                    v.Span,
                    headDim,
                    rowStride,
                    output.Span.Slice(paddedOffset + (start * rowStride), rows * rowStride),
                    rowStride);
                value += Stopwatch.GetTimestamp() - mark;
            }

            if (profile is not null)
            {
                Interlocked.Add(ref transposeTicks, transpose);
                Interlocked.Add(ref scoreTicks, score);
                Interlocked.Add(ref softmaxTicks, soft);
                Interlocked.Add(ref valueTicks, value);
            }
        });

        if (profile is not null)
        {
            profile.AddThreadTicks("attention transpose", transposeTicks, heads);
            profile.AddThreadTicks("attention scores", scoreTicks, heads);
            profile.AddThreadTicks("attention softmax", softmaxTicks, heads);
            profile.AddThreadTicks("attention values", valueTicks, heads);
        }
    }
}

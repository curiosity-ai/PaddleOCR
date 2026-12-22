using PaddleOcrSharp.Core;

namespace PaddleOcrSharp.Models.Language;

/// <summary>
/// The ERNIE-4.5 causal decoder of PaddleOCR-VL, with a key/value cache and grouped-query
/// attention.
/// </summary>
/// <remarks>
/// Port of <c>Ernie4_5Model</c> / <c>Ernie4_5DecoderLayer</c> / <c>Ernie4_5Attention</c> from
/// <c>modeling_paddleocr_vl.py</c>. All projections are bias-free (<c>use_bias = false</c>) and
/// the norms are RMS norms in float32.
/// </remarks>
public sealed class ErnieDecoder
{
    private readonly LanguageConfig _config;
    private readonly MRotaryEmbedding _rope;
    private readonly LayerWeights[] _layers;
    private readonly float[] _finalNorm;
    private readonly WeightMatrix _embeddings;
    private readonly WeightMatrix _lmHead;

    /// <summary>Loads the decoder from a checkpoint.</summary>
    /// <param name="weights">Open checkpoint.</param>
    /// <param name="config">Decoder hyper-parameters.</param>
    /// <param name="prefix">Parameter-name prefix; the shipped checkpoint uses <c>model.</c>.</param>
    /// <param name="lmHeadName">Name of the output projection.</param>
    public ErnieDecoder(
        WeightStore weights,
        LanguageConfig config,
        string prefix = "model.",
        string lmHeadName = "lm_head.weight")
    {
        _config = config;
        _rope = new MRotaryEmbedding(config);
        _embeddings = weights.Matrix(prefix + "embed_tokens.weight");
        _lmHead = weights.Matrix(lmHeadName, WeightRole.Decoder);
        _finalNorm = weights.Vector(prefix + "norm.weight");

        _layers = new LayerWeights[config.NumHiddenLayers];
        for (int i = 0; i < config.NumHiddenLayers; i++)
        {
            string layer = $"{prefix}layers.{i}.";
            _layers[i] = new LayerWeights
            {
                InputNorm = weights.Vector(layer + "input_layernorm.weight"),
                PostAttentionNorm = weights.Vector(layer + "post_attention_layernorm.weight"),
                Query = weights.Matrix(layer + "self_attn.q_proj.weight", WeightRole.Decoder),
                Key = weights.Matrix(layer + "self_attn.k_proj.weight", WeightRole.Decoder),
                Value = weights.Matrix(layer + "self_attn.v_proj.weight", WeightRole.Decoder),
                Output = weights.Matrix(layer + "self_attn.o_proj.weight", WeightRole.Decoder),
                Gate = weights.Matrix(layer + "mlp.gate_proj.weight", WeightRole.Decoder),
                Up = weights.Matrix(layer + "mlp.up_proj.weight", WeightRole.Decoder),
                Down = weights.Matrix(layer + "mlp.down_proj.weight", WeightRole.Decoder),
            };
        }
    }

    private ErnieDecoder(ErnieDecoder source)
    {
        _config = source._config;
        _rope = source._rope;
        _embeddings = source._embeddings;
        _finalNorm = source._finalNorm;
        _lmHead = source._lmHead.WithInt4();
        _layers = [.. source._layers.Select(layer => new LayerWeights
        {
            InputNorm = layer.InputNorm,
            PostAttentionNorm = layer.PostAttentionNorm,
            Query = layer.Query.WithInt4(),
            Key = layer.Key.WithInt4(),
            Value = layer.Value.WithInt4(),
            Output = layer.Output.WithInt4(),
            Gate = layer.Gate.WithInt4(),
            Up = layer.Up.WithInt4(),
            Down = layer.Down.WithInt4(),
        })];
    }

    /// <summary>
    /// The draft model of speculative decoding: this decoder with its single-row products done in
    /// four bits. It has the same geometry, so it reads and extends the same cache.
    /// </summary>
    internal ErnieDecoder CreateDraft() => new(this);

    /// <summary>
    /// Whether a draft would pay here: it needs the integer instruction, and checking several tokens
    /// has to cost about what one does, which takes the tiles.
    /// </summary>
    internal bool CanDraft => Int4Weights.Supported && GemmAmx.Applies(_lmHead) && Int4Weights.Fits(_lmHead)
        && _layers.All(layer => GemmAmx.Applies(layer.Gate) && Int4Weights.Fits(layer.Query)
            && Int4Weights.Fits(layer.Output) && Int4Weights.Fits(layer.Down));

    /// <summary>Decoder configuration.</summary>
    public LanguageConfig Config => _config;

    /// <summary>Creates a cache sized for this decoder.</summary>
    public KvCache CreateCache(int capacity = 1024) =>
        new(_config.NumHiddenLayers, _config.KeyValueWidth, capacity);

    /// <summary>
    /// Looks up token embeddings into <paramref name="destination"/>, shaped
    /// <c>[tokens.Length, hiddenSize]</c>.
    /// </summary>
    public void Embed(ReadOnlySpan<int> tokens, Span<float> destination)
    {
        int width = _config.HiddenSize;
        for (int i = 0; i < tokens.Length; i++)
        {
            _embeddings.CopyRow(tokens[i], destination.Slice(i * width, width));
        }
    }

    /// <summary>
    /// Runs the decoder over <paramref name="hidden"/> and appends the new keys and values to
    /// <paramref name="cache"/>.
    /// </summary>
    /// <param name="hidden">Input embeddings, <c>[tokens, hiddenSize]</c>. Overwritten in place.</param>
    /// <param name="tokenCount">Number of tokens in <paramref name="hidden"/>.</param>
    /// <param name="positions">Position ids for those tokens.</param>
    /// <param name="cache">Key/value cache; its current length is the number of past tokens.</param>
    /// <param name="trace">Optional activation recorder.</param>
    /// <param name="profile">
    /// Optional collector for where the step's time went. The decoder was the one stage with no
    /// per-part instrumentation, and a single-token step is nothing like a prefill: it reads every
    /// weight once and does one multiply-add with each, so what limits it is not what limits the
    /// same code over a thousand rows.
    /// </param>
    public void Forward(
        Memory<float> hidden,
        int tokenCount,
        PositionIds positions,
        KvCache cache,
        Vision.VisionTrace? trace = null,
        Vision.StageProfile? profile = null)
    {
        if (positions.Length < tokenCount)
        {
            throw new ArgumentException("Fewer position ids than tokens.", nameof(positions));
        }

        int width = _config.HiddenSize;
        int headDim = _config.HeadDim;
        int queryHeads = _config.NumAttentionHeads;
        int keyValueHeads = _config.NumKeyValueHeads;
        int groups = _config.NumKeyValueGroups;
        int queryWidth = _config.QueryWidth;
        int keyValueWidth = _config.KeyValueWidth;

        int pastLength = cache.Length;
        cache.Reserve(tokenCount);

        using PooledBuffer normed = TensorPool.Rent(tokenCount * width);
        using PooledBuffer queries = TensorPool.Rent(tokenCount * queryWidth);
        using PooledBuffer keys = TensorPool.Rent(tokenCount * keyValueWidth);
        using PooledBuffer values = TensorPool.Rent(tokenCount * keyValueWidth);
        using PooledBuffer attention = TensorPool.Rent(tokenCount * queryWidth);
        using PooledBuffer gate = TensorPool.Rent(tokenCount * _config.IntermediateSize);
        using PooledBuffer up = TensorPool.Rent(tokenCount * _config.IntermediateSize);
        using PooledBuffer cos = TensorPool.Rent(tokenCount * _rope.HalfHeadDim);
        using PooledBuffer sin = TensorPool.Rent(tokenCount * _rope.HalfHeadDim);

        for (int i = 0; i < tokenCount; i++)
        {
            _rope.Fill(
                positions.Temporal[i],
                positions.Height[i],
                positions.Width[i],
                cos.Span.Slice(i * _rope.HalfHeadDim, _rope.HalfHeadDim),
                sin.Span.Slice(i * _rope.HalfHeadDim, _rope.HalfHeadDim));
        }

        for (int layerIndex = 0; layerIndex < _layers.Length; layerIndex++)
        {
            LayerWeights layer = _layers[layerIndex];

            using (profile?.Measure("norm"))
            {
                Kernels.CopyParallel(hidden[..(tokenCount * width)], normed.Memory);
                Norms.RmsNormParallel(normed.Memory, width, layer.InputNorm, _config.RmsNormEps);
            }

            using (profile?.Measure("qkv gemm"))
            {
                Gemm.LinearMany(
                    normed.Memory,
                    tokenCount,
                    width,
                    [
                        new Gemm.LinearPart(layer.Query, default, queries.Memory),
                        new Gemm.LinearPart(layer.Key, default, keys.Memory),
                        new Gemm.LinearPart(layer.Value, default, values.Memory),
                    ]);
            }

            using (profile?.Measure("rope"))
            {
                ApplyRopeParallel(queries.Memory, tokenCount, queryHeads, headDim, cos.Memory, sin.Memory);
                ApplyRopeParallel(keys.Memory, tokenCount, keyValueHeads, headDim, cos.Memory, sin.Memory);
            }

            using (profile?.Measure("cache write"))
            {
                keys.Span[..(tokenCount * keyValueWidth)].CopyTo(cache.KeySlot(layerIndex, pastLength, tokenCount));
                values.Span[..(tokenCount * keyValueWidth)].CopyTo(cache.ValueSlot(layerIndex, pastLength, tokenCount));
            }

            using (profile?.Measure("attention"))
            {
                CausalAttention(
                    queries.Memory,
                    cache,
                    layerIndex,
                    pastLength,
                    tokenCount,
                    queryHeads,
                    keyValueHeads,
                    groups,
                    headDim,
                    attention.Memory);
            }

            using (profile?.Measure("out gemm"))
            {
                Gemm.Linear(attention.Memory, tokenCount, queryWidth, layer.Output, default, normed.Memory, width);
            }

            using (profile?.Measure("residual"))
            {
                Kernels.AddInPlaceParallel(hidden[..(tokenCount * width)], normed.Memory);
            }

            using (profile?.Measure("norm"))
            {
                Kernels.CopyParallel(hidden[..(tokenCount * width)], normed.Memory);
                Norms.RmsNormParallel(normed.Memory, width, layer.PostAttentionNorm, _config.RmsNormEps);
            }

            using (profile?.Measure("mlp gemm"))
            {
                Gemm.LinearMany(
                    normed.Memory,
                    tokenCount,
                    width,
                    [
                        new Gemm.LinearPart(layer.Gate, default, gate.Memory),
                        new Gemm.LinearPart(layer.Up, default, up.Memory),
                    ]);
            }

            using (profile?.Measure("silu"))
            {
                Kernels.SiluParallel(gate.Memory);
                Kernels.MultiplyInPlaceParallel(gate.Memory, up.Memory);
            }

            using (profile?.Measure("mlp gemm"))
            {
                Gemm.Linear(
                    gate.Memory, tokenCount, _config.IntermediateSize, layer.Down, default, normed.Memory, width);
            }

            using (profile?.Measure("residual"))
            {
                Kernels.AddInPlaceParallel(hidden[..(tokenCount * width)], normed.Memory);
            }

            trace?.Record($"lm_layer{layerIndex}", hidden.Span, tokenCount, width);
        }

        cache.Advance(tokenCount);

        Norms.RmsNormParallel(hidden[..(tokenCount * width)], width, _finalNorm, _config.RmsNormEps);
        trace?.Record("lm_norm", hidden.Span, tokenCount, width);
    }

    /// <summary>
    /// One decoding step for a batch of independent sequences, each with its own cache.
    /// </summary>
    /// <param name="hidden">
    /// One row per sequence, <c>[batch, hiddenSize]</c>, overwritten with the step's output.
    /// </param>
    /// <param name="batch">Number of sequences in <paramref name="hidden"/>.</param>
    /// <param name="positions">
    /// Absolute position of each sequence's new token. Generated tokens are pure text, so all
    /// three rotary axes take the same value.
    /// </param>
    /// <param name="caches">One cache per sequence, each at its own length.</param>
    /// <param name="profile">Optional collector for where the step's time went.</param>
    /// <remarks>
    /// <para>
    /// A single-token decode reads all 255M decoder parameters and does one multiply-add with
    /// each, so it is bound by how fast the weights arrive and not by the arithmetic. Stepping
    /// <paramref name="batch"/> sequences together reads them once for <paramref name="batch"/>
    /// tokens: the projections become a <c>[batch, width]</c> matrix product over the same weight,
    /// and everything but attention is shared. The sequences are independent — different prompts,
    /// different lengths, different caches — so only attention has to be done per sequence, and it
    /// is the one part that reads no weights at all.
    /// </para>
    /// <para>
    /// The rows are otherwise exactly what <see cref="Forward"/> would have computed for each
    /// sequence on its own, in the same order, except that the matrix product reaches four or more
    /// rows and so takes <c>Gemm.Linear</c>'s widened-panel kernel rather than its single-row one.
    /// Those two accumulate the same products in different groupings, so a batched logit can differ
    /// in its last bits from an unbatched one — the same difference that already separates a
    /// prefill from a decode step.
    /// </para>
    /// </remarks>
    public void ForwardBatch(
        Memory<float> hidden,
        int batch,
        ReadOnlySpan<int> positions,
        KvCache[] caches,
        Vision.StageProfile? profile = null)
    {
        ArgumentNullException.ThrowIfNull(caches);
        if (positions.Length < batch || caches.Length < batch)
        {
            throw new ArgumentException("Fewer positions or caches than sequences.", nameof(batch));
        }

        int width = _config.HiddenSize;
        int headDim = _config.HeadDim;
        int queryHeads = _config.NumAttentionHeads;
        int keyValueHeads = _config.NumKeyValueHeads;
        int groups = _config.NumKeyValueGroups;
        int queryWidth = _config.QueryWidth;
        int keyValueWidth = _config.KeyValueWidth;

        using PooledBuffer normed = TensorPool.Rent(batch * width);
        using PooledBuffer queries = TensorPool.Rent(batch * queryWidth);
        using PooledBuffer keys = TensorPool.Rent(batch * keyValueWidth);
        using PooledBuffer values = TensorPool.Rent(batch * keyValueWidth);
        using PooledBuffer attention = TensorPool.Rent(batch * queryWidth);
        using PooledBuffer gate = TensorPool.Rent(batch * _config.IntermediateSize);
        using PooledBuffer up = TensorPool.Rent(batch * _config.IntermediateSize);
        using PooledBuffer cos = TensorPool.Rent(batch * _rope.HalfHeadDim);
        using PooledBuffer sin = TensorPool.Rent(batch * _rope.HalfHeadDim);

        int[] past = new int[batch];
        int longest = 0;
        for (int b = 0; b < batch; b++)
        {
            past[b] = caches[b].Length;
            longest = Math.Max(longest, past[b] + 1);
            caches[b].Reserve(1);
            _rope.Fill(
                positions[b],
                positions[b],
                positions[b],
                cos.Span.Slice(b * _rope.HalfHeadDim, _rope.HalfHeadDim),
                sin.Span.Slice(b * _rope.HalfHeadDim, _rope.HalfHeadDim));
        }

        for (int layerIndex = 0; layerIndex < _layers.Length; layerIndex++)
        {
            LayerWeights layer = _layers[layerIndex];

            using (profile?.Measure("norm"))
            {
                Kernels.CopyParallel(hidden[..(batch * width)], normed.Memory);
                Norms.RmsNormParallel(normed.Memory, width, layer.InputNorm, _config.RmsNormEps);
            }

            using (profile?.Measure("qkv gemm"))
            {
                Gemm.LinearMany(
                    normed.Memory,
                    batch,
                    width,
                    [
                        new Gemm.LinearPart(layer.Query, default, queries.Memory),
                        new Gemm.LinearPart(layer.Key, default, keys.Memory),
                        new Gemm.LinearPart(layer.Value, default, values.Memory),
                    ]);
            }

            using (profile?.Measure("rope"))
            {
                for (int b = 0; b < batch; b++)
                {
                    ReadOnlySpan<float> rowCos = cos.Span.Slice(b * _rope.HalfHeadDim, _rope.HalfHeadDim);
                    ReadOnlySpan<float> rowSin = sin.Span.Slice(b * _rope.HalfHeadDim, _rope.HalfHeadDim);
                    ApplyRope(queries.Span.Slice(b * queryWidth, queryWidth), 1, queryHeads, headDim, rowCos, rowSin);
                    ApplyRope(
                        keys.Span.Slice(b * keyValueWidth, keyValueWidth), 1, keyValueHeads, headDim, rowCos, rowSin);
                }
            }

            using (profile?.Measure("cache write"))
            {
                for (int b = 0; b < batch; b++)
                {
                    keys.Span.Slice(b * keyValueWidth, keyValueWidth)
                        .CopyTo(caches[b].KeySlot(layerIndex, past[b], 1));
                    values.Span.Slice(b * keyValueWidth, keyValueWidth)
                        .CopyTo(caches[b].ValueSlot(layerIndex, past[b], 1));
                }
            }

            using (profile?.Measure("attention"))
            {
                BatchAttention(
                    queries.Memory, caches, past, layerIndex, batch, longest,
                    queryHeads, groups, headDim, keyValueWidth, queryWidth, attention.Memory);
            }

            using (profile?.Measure("out gemm"))
            {
                Gemm.Linear(attention.Memory, batch, queryWidth, layer.Output, default, normed.Memory, width);
            }

            using (profile?.Measure("residual"))
            {
                Kernels.AddInPlaceParallel(hidden[..(batch * width)], normed.Memory);
            }

            using (profile?.Measure("norm"))
            {
                Kernels.CopyParallel(hidden[..(batch * width)], normed.Memory);
                Norms.RmsNormParallel(normed.Memory, width, layer.PostAttentionNorm, _config.RmsNormEps);
            }

            using (profile?.Measure("mlp gemm"))
            {
                Gemm.LinearMany(
                    normed.Memory,
                    batch,
                    width,
                    [
                        new Gemm.LinearPart(layer.Gate, default, gate.Memory),
                        new Gemm.LinearPart(layer.Up, default, up.Memory),
                    ]);
            }

            using (profile?.Measure("silu"))
            {
                Kernels.SiluParallel(gate.Memory);
                Kernels.MultiplyInPlaceParallel(gate.Memory, up.Memory);
            }

            using (profile?.Measure("mlp gemm"))
            {
                Gemm.Linear(
                    gate.Memory, batch, _config.IntermediateSize, layer.Down, default, normed.Memory, width);
            }

            using (profile?.Measure("residual"))
            {
                Kernels.AddInPlaceParallel(hidden[..(batch * width)], normed.Memory);
            }
        }

        for (int b = 0; b < batch; b++)
        {
            caches[b].Advance(1);
        }

        Norms.RmsNormParallel(hidden[..(batch * width)], width, _finalNorm, _config.RmsNormEps);
    }

    /// <summary>
    /// Grouped-query attention for one batched step: every sequence attends to its own history.
    /// </summary>
    private void BatchAttention(
        ReadOnlyMemory<float> queries,
        KvCache[] caches,
        int[] past,
        int layer,
        int batch,
        int longest,
        int queryHeads,
        int groups,
        int headDim,
        int keyValueWidth,
        int queryWidth,
        Memory<float> output)
    {
        if (StepAttention.Applies(headDim, groups))
        {
            StepAttentionBatch(queries, caches, past, layer, batch, queryHeads, groups, headDim, keyValueWidth, queryWidth, output);
            return;
        }

        BatchAttentionByHead(
            queries, caches, past, layer, batch, queryHeads, groups, headDim, keyValueWidth, queryWidth, output);
    }

    private unsafe void StepAttentionBatch(
        ReadOnlyMemory<float> queries,
        KvCache[] caches,
        int[] past,
        int layer,
        int batch,
        int queryHeads,
        int groups,
        int headDim,
        int keyValueWidth,
        int queryWidth,
        Memory<float> output)
    {
        float scale = _config.AttentionScale;
        int sets = queryHeads / StepAttention.Heads;
        Parallelism.For(batch * sets, index =>
        {
            int sequence = index / sets;
            int head = index % sets * StepAttention.Heads;
            int visible = past[sequence] + 1;
            int at = (sequence * queryWidth) + (head * headDim);
            int shared = head / groups * headDim;
            fixed (float* q = queries.Span[at..], o = output.Span[at..])
            fixed (float* k = caches[sequence].KeyWindow(layer, visible).Span[shared..])
            fixed (float* v = caches[sequence].ValueWindow(layer, visible).Span[shared..])
            {
                StepAttention.Run(q, k, v, keyValueWidth, visible, headDim, scale, o);
            }
        });
    }

    private void BatchAttentionByHead(
        ReadOnlyMemory<float> queries,
        KvCache[] caches,
        int[] past,
        int layer,
        int batch,
        int queryHeads,
        int groups,
        int headDim,
        int keyValueWidth,
        int queryWidth,
        Memory<float> output)
    {
        float scale = _config.AttentionScale;

        Parallelism.For(
            batch * queryHeads,
            index =>
            {
                int sequence = index / queryHeads;
                int head = index % queryHeads;
                int keyValueHead = head / groups;
                int limit = past[sequence] + 1;

                KvCache cache = caches[sequence];
                ReadOnlySpan<float> keySpan = cache.KeyWindow(layer, limit).Span;
                ReadOnlySpan<float> valueSpan = cache.ValueWindow(layer, limit).Span;
                ReadOnlySpan<float> query = queries.Span
                    .Slice((sequence * queryWidth) + (head * headDim), headDim);
                using PooledBuffer scores = TensorPool.Rent(limit);
                Span<float> scoreSpan = scores.Span;

                int keyOffset = keyValueHead * headDim;
                for (int j = 0; j < limit; j++)
                {
                    scoreSpan[j] = Gemm.Dot(query, keySpan.Slice((j * keyValueWidth) + keyOffset, headDim)) * scale;
                }

                Kernels.Softmax(scoreSpan);

                Span<float> target = output.Span.Slice((sequence * queryWidth) + (head * headDim), headDim);
                target.Clear();
                for (int j = 0; j < limit; j++)
                {
                    float weight = scoreSpan[j];
                    if (weight != 0f)
                    {
                        Kernels.AddScaled(target, valueSpan.Slice((j * keyValueWidth) + keyOffset, headDim), weight);
                    }
                }
            });
    }

    /// <summary>
    /// Projects one hidden state onto the vocabulary.
    /// </summary>
    /// <remarks>
    /// Only the row that will be sampled is projected: the head is a 103 424 × 1024 matrix, so
    /// running it over a whole prefill would dominate the forward pass for no benefit.
    /// </remarks>
    public void Logits(ReadOnlyMemory<float> hiddenRow, Memory<float> logits) =>
        Gemm.Linear(hiddenRow, 1, _config.HiddenSize, _lmHead, default, logits, _config.VocabSize);

    /// <summary>
    /// Projects <paramref name="rows"/> hidden states onto the vocabulary at once.
    /// </summary>
    /// <param name="hidden">Hidden states, <c>[rows, hiddenSize]</c>.</param>
    /// <param name="rows">Number of states.</param>
    /// <param name="logits">Receives <c>[rows, vocabSize]</c>.</param>
    /// <remarks>
    /// The head is 106M parameters — 212 MB of bfloat16 — and a decode step reads every one of
    /// them to produce a single token's logits. Projecting a batch of states together reads them
    /// once for the whole batch, which is the largest single item in a batched step's saving.
    /// </remarks>
    public void Logits(ReadOnlyMemory<float> hidden, int rows, Memory<float> logits) =>
        Gemm.Linear(hidden, rows, _config.HiddenSize, _lmHead, default, logits, _config.VocabSize);

    private void ApplyRopeParallel(
        Memory<float> projection, int tokenCount, int heads, int headDim, ReadOnlyMemory<float> cos, ReadOnlyMemory<float> sin)
    {
        if (tokenCount < 64)
        {
            ApplyRope(projection.Span, tokenCount, heads, headDim, cos.Span, sin.Span);
        }
        else
        {
            ApplyRopeChunked(projection, tokenCount, heads, headDim, cos, sin);
        }
    }

    private void ApplyRopeChunked(
        Memory<float> projection, int tokenCount, int heads, int headDim, ReadOnlyMemory<float> cos, ReadOnlyMemory<float> sin)
    {
        const int Chunk = 32;
        int width = heads * headDim;
        int half = _rope.HalfHeadDim;
        Parallelism.For((tokenCount + Chunk - 1) / Chunk, index =>
        {
            int start = index * Chunk;
            int count = Math.Min(Chunk, tokenCount - start);
            ApplyRope(
                projection.Span.Slice(start * width, count * width), count, heads, headDim,
                cos.Span.Slice(start * half, count * half), sin.Span.Slice(start * half, count * half));
        });
    }

    private void ApplyRope(
        Span<float> projection,
        int tokenCount,
        int heads,
        int headDim,
        ReadOnlySpan<float> cos,
        ReadOnlySpan<float> sin)
    {
        int width = heads * headDim;
        int half = _rope.HalfHeadDim;

        for (int token = 0; token < tokenCount; token++)
        {
            ReadOnlySpan<float> tokenCos = cos.Slice(token * half, half);
            ReadOnlySpan<float> tokenSin = sin.Slice(token * half, half);
            Span<float> row = projection.Slice(token * width, width);

            for (int head = 0; head < heads; head++)
            {
                _rope.Apply(row.Slice(head * headDim, headDim), tokenCos, tokenSin);
            }
        }
    }

    /// <summary>
    /// Grouped-query causal attention against the cache.
    /// </summary>
    /// <remarks>
    /// Query <c>i</c> of this batch sits at absolute position <c>pastLength + i</c> and may attend
    /// to keys <c>0 .. pastLength + i</c>. Work is parallelised over (head, query) pairs; each
    /// worker keeps one score buffer for the whole visible history.
    /// </remarks>
    private void CausalAttention(
        ReadOnlyMemory<float> queries,
        KvCache cache,
        int layer,
        int pastLength,
        int tokenCount,
        int queryHeads,
        int keyValueHeads,
        int groups,
        int headDim,
        Memory<float> output)
    {
        int keyValueWidth = keyValueHeads * headDim;
        int visible = pastLength + tokenCount;
        float scale = _config.AttentionScale;

        // `Advance` runs once after every layer has been processed, so the cache's published
        // length still excludes this batch; read the window that covers it explicitly.
        ReadOnlyMemory<float> keyMemory = cache.KeyWindow(layer, visible);
        ReadOnlyMemory<float> valueMemory = cache.ValueWindow(layer, visible);

        // Packing the keys and values pays once a prompt's worth of queries reads them.
        if (AttentionAmx.Available && tokenCount >= AttentionAmx.Rows)
        {
            CausalAttentionAmx(
                queries, keyMemory, valueMemory, pastLength, tokenCount, queryHeads, keyValueHeads, groups, headDim, scale, output);
            return;
        }

        if (StepAttention.Applies(headDim, groups))
        {
            StepAttentionCausal(
                queries, keyMemory, valueMemory, pastLength, tokenCount, queryHeads, groups, headDim, keyValueWidth, scale, output);
            return;
        }

        CausalAttentionVector(
            queries, keyMemory, valueMemory, pastLength, tokenCount, queryHeads, groups, headDim, keyValueWidth, scale, output);
    }

    // Both apart from the method above because a method that contains a lambda allocates its
    // display class on entry, whichever branch runs.
    private static unsafe void CausalAttentionAmx(
        ReadOnlyMemory<float> queries,
        ReadOnlyMemory<float> keys,
        ReadOnlyMemory<float> values,
        int pastLength,
        int tokenCount,
        int queryHeads,
        int keyValueHeads,
        int groups,
        int headDim,
        float scale,
        Memory<float> output)
    {
        int visible = pastLength + tokenCount;
        int keyValueWidth = keyValueHeads * headDim;
        int queryWidth = queryHeads * headDim;
        int keyLength = AttentionAmx.KeyLength(visible, headDim);
        int valueLength = AttentionAmx.ValueLength(visible, headDim);
        using PooledBuffer packedKeys = TensorPool.Rent(keyLength * keyValueHeads);
        using PooledBuffer packedValues = TensorPool.Rent(valueLength * keyValueHeads);
        Memory<float> packedKeyMemory = packedKeys.Memory, packedValueMemory = packedValues.Memory;

        Parallelism.For(keyValueHeads * 2, index =>
        {
            int head = index >> 1;
            bool isKey = (index & 1) == 0;
            fixed (float* source = (isKey ? keys : values).Span[(head * headDim)..])
            fixed (float* target = (isKey
                ? packedKeyMemory.Slice(head * keyLength, keyLength)
                : packedValueMemory.Slice(head * valueLength, valueLength)).Span)
            {
                if (isKey)
                {
                    AttentionAmx.PackKeys(source, keyValueWidth, visible, headDim, target);
                }
                else
                {
                    AttentionAmx.PackValues(source, keyValueWidth, visible, headDim, target);
                }
            }
        });

        Parallelism.For(queryHeads, head =>
        {
            int shared = head / groups;
            using PooledBuffer scratch = TensorPool.Rent(AttentionAmx.ScratchLength(visible, headDim));
            fixed (float* q = queries.Span[(head * headDim)..], o = output.Span[(head * headDim)..], ps = scratch.Span)
            fixed (float* pk = packedKeyMemory.Span[(shared * keyLength)..], pv = packedValueMemory.Span[(shared * valueLength)..])
            {
                for (int start = 0; start < tokenCount; start += AttentionAmx.Rows)
                {
                    AttentionAmx.Run(
                        q + ((long)start * queryWidth), queryWidth, Math.Min(AttentionAmx.Rows, tokenCount - start), visible,
                        headDim, pk, pv, scale, pastLength + start + 1, o + ((long)start * queryWidth), queryWidth, ps);
                }
            }
        });
    }

    private static unsafe void StepAttentionCausal(
        ReadOnlyMemory<float> queries,
        ReadOnlyMemory<float> keys,
        ReadOnlyMemory<float> values,
        int pastLength,
        int tokenCount,
        int queryHeads,
        int groups,
        int headDim,
        int keyValueWidth,
        float scale,
        Memory<float> output)
    {
        // Runs of tokens short enough to spread and long enough to find the history in L2 again.
        const int Run = 8;
        int queryWidth = queryHeads * headDim;
        int sets = queryHeads / StepAttention.Heads;
        int runs = (tokenCount + Run - 1) / Run;
        Parallelism.For(sets * runs, index =>
        {
            int head = index % sets * StepAttention.Heads;
            int first = index / sets * Run;
            int shared = head / groups * headDim;
            fixed (float* q = queries.Span[(head * headDim)..], o = output.Span[(head * headDim)..])
            fixed (float* k = keys.Span[shared..], v = values.Span[shared..])
            {
                for (int token = first; token < Math.Min(tokenCount, first + Run); token++)
                {
                    long at = (long)token * queryWidth;
                    StepAttention.Run(q + at, k, v, keyValueWidth, pastLength + token + 1, headDim, scale, o + at);
                }
            }
        });
    }

    private static void CausalAttentionVector(
        ReadOnlyMemory<float> queries,
        ReadOnlyMemory<float> keyMemory,
        ReadOnlyMemory<float> valueMemory,
        int pastLength,
        int tokenCount,
        int queryHeads,
        int groups,
        int headDim,
        int keyValueWidth,
        float scale,
        Memory<float> output)
    {
        int queryWidth = queryHeads * headDim;
        Parallelism.For(
            queryHeads * tokenCount,
            index =>
            {
                int head = index / tokenCount;
                int token = index % tokenCount;
                int keyValueHead = head / groups;
                int limit = pastLength + token + 1;

                ReadOnlySpan<float> query = queries.Span.Slice((token * queryWidth) + (head * headDim), headDim);
                ReadOnlySpan<float> keySpan = keyMemory.Span;
                ReadOnlySpan<float> valueSpan = valueMemory.Span;
                using PooledBuffer scores = TensorPool.Rent(limit);
                Span<float> scoreSpan = scores.Span;

                int keyOffset = keyValueHead * headDim;
                for (int j = 0; j < limit; j++)
                {
                    scoreSpan[j] = Gemm.Dot(query, keySpan.Slice((j * keyValueWidth) + keyOffset, headDim)) * scale;
                }

                Kernels.Softmax(scoreSpan);

                Span<float> target = output.Span.Slice((token * queryWidth) + (head * headDim), headDim);
                target.Clear();
                for (int j = 0; j < limit; j++)
                {
                    float weight = scoreSpan[j];
                    if (weight != 0f)
                    {
                        Kernels.AddScaled(target, valueSpan.Slice((j * keyValueWidth) + keyOffset, headDim), weight);
                    }
                }
            });
    }

    private sealed class LayerWeights
    {
        public required float[] InputNorm { get; init; }

        public required float[] PostAttentionNorm { get; init; }

        public required WeightMatrix Query { get; init; }

        public required WeightMatrix Key { get; init; }

        public required WeightMatrix Value { get; init; }

        public required WeightMatrix Output { get; init; }

        public required WeightMatrix Gate { get; init; }

        public required WeightMatrix Up { get; init; }

        public required WeightMatrix Down { get; init; }
    }
}

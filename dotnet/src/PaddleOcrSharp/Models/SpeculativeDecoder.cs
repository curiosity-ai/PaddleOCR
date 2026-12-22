using System.Numerics.Tensors;
using PaddleOcrSharp.Core;
using PaddleOcrSharp.Models.Language;
using Tensor = PaddleOcrSharp.Core.Tensor;

namespace PaddleOcrSharp.Models;

/// <summary>
/// Speculative greedy decoding of one sequence: a four-bit copy of the decoder proposes a few tokens, and
/// the decoder checks them all in one pass.
/// </summary>
/// <remarks>
/// <para>
/// A decode step is bound by reading 721 MB of weights, and reading them for eight rows takes about as
/// long as for one. The proposals make those rows. They are kept up to the first one that is not what
/// the decoder itself chooses, and there the decoder's choice is taken, so the sequence is the one it
/// would have produced alone.
/// </para>
/// <para>
/// The copy has the decoder's geometry and extends the decoder's own cache, whose exact history makes its
/// guesses better; the pass that checks them overwrites what it wrote.
/// </para>
/// </remarks>
internal sealed class SpeculativeDecoder(ErnieDecoder decoder)
{
    /// <summary>Most tokens proposed at once.</summary>
    internal const int MaximumDraft = 12;

    /// <summary>
    /// Steps a sequence takes on its own before the copy is made: shorter tails are done before it is.
    /// </summary>
    internal const int Patience = 16;

    /// <summary>
    /// Lead of the best proposal over the second below which the copy stops guessing. The next
    /// proposals only count if this one is right.
    /// </summary>
    private const float MinimumLead = 1.5f;

    private readonly ErnieDecoder _decoder = decoder;
    private readonly Lazy<ErnieDecoder> _draft = new(decoder.CreateDraft);
    private long _proposed;
    private long _accepted;

    /// <summary>How a round ended.</summary>
    internal enum Outcome
    {
        /// <summary>The logits hold the next choice.</summary>
        Continue,

        /// <summary>The sequence produced its stop token.</summary>
        Finished,

        /// <summary>The sequence fell into a cycle.</summary>
        Looping,

        /// <summary>The sequence used up its budget.</summary>
        OutOfBudget,
    }

    /// <summary>Tokens proposed so far, for tests and diagnostics.</summary>
    internal long Proposed => Interlocked.Read(ref _proposed);

    /// <summary>Of those, the ones the decoder agreed with.</summary>
    internal long Accepted => Interlocked.Read(ref _accepted);

    /// <summary>
    /// Takes the last generated token through the decoder, together with what the copy expects to
    /// follow it, and appends the tokens the decoder confirms.
    /// </summary>
    /// <param name="cache">The sequence's cache, up to but without the last token.</param>
    /// <param name="generated">Tokens so far; the last one has not been through the decoder.</param>
    /// <param name="position">Rotary position of that last token.</param>
    /// <param name="logits">Receives the logits the next token is chosen from.</param>
    /// <param name="loop">The sequence's cycle detector.</param>
    /// <param name="options">The sequence's options.</param>
    /// <param name="endToken">The stop token.</param>
    internal Outcome Step(
        KvCache cache,
        List<int> generated,
        int position,
        Memory<float> logits,
        LoopDetector loop,
        GenerationOptions options,
        int endToken)
    {
        ErnieDecoder draft = _draft.Value;
        int width = _decoder.Config.HiddenSize;
        int vocabulary = _decoder.Config.VocabSize;
        int past = cache.Length;

        Span<int> tokens = stackalloc int[MaximumDraft + 1];
        tokens[0] = generated[^1];
        int rows = 1;

        // The confirmed tokens and the decoder's next choice must fit the budget.
        int limit = Math.Min(MaximumDraft, options.MaxNewTokens - generated.Count - 1);
        using (Tensor step = Tensor.Rent(1, width))
        {
            while (rows <= limit)
            {
                draft.Embed(tokens.Slice(rows - 1, 1), step.Span);
                draft.Forward(step.Memory, 1, PositionIds.Sequential(1, position + rows - 1), cache);
                draft.Logits(step.Memory, logits);

                int best = TensorPrimitives.IndexOfMax(logits.Span);
                float lead = logits.Span[best];
                logits.Span[best] = float.NegativeInfinity;
                lead -= TensorPrimitives.Max(logits.Span);
                if (best == endToken || (lead < MinimumLead && rows > 1))
                {
                    break;
                }

                tokens[rows++] = best;
                if (lead < MinimumLead)
                {
                    break;
                }
            }
        }

        cache.Truncate(past);

        using Tensor hidden = Tensor.Rent(rows, width);
        _decoder.Embed(tokens[..rows], hidden.Span);
        _decoder.Forward(hidden.Memory, rows, PositionIds.Sequential(rows, position), cache);
        using PooledBuffer choices = TensorPool.Rent(rows * vocabulary);
        _decoder.Logits(hidden.Memory, rows, choices.Memory);
        Interlocked.Add(ref _proposed, rows - 1);

        for (int row = 0; ; row++)
        {
            ReadOnlySpan<float> current = choices.Span.Slice(row * vocabulary, vocabulary);
            int token = TensorPrimitives.IndexOfMax(current);
            if (row == rows - 1 || token != tokens[row + 1])
            {
                // The caller chooses from these, exactly as after an ordinary step.
                current.CopyTo(logits.Span);
                cache.Truncate(past + row + 1);
                return Outcome.Continue;
            }

            Interlocked.Increment(ref _accepted);
            generated.Add(token);
            if (loop.IsLooping(generated))
            {
                return Outcome.Looping;
            }

            if (generated.Count >= options.MaxNewTokens)
            {
                return Outcome.OutOfBudget;
            }
        }
    }
}

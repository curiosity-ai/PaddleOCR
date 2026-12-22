using System.Numerics.Tensors;
using PaddleOcrSharp.Models;
using PaddleOcrSharp.Models.Language;
using PaddleOcrSharp.Tests.Fixtures;
using Tensor = PaddleOcrSharp.Core.Tensor;

namespace PaddleOcrSharp.Tests.Models;

/// <summary>Speculative decoding must produce the decoder's own greedy sequence, token for token.</summary>
[Collection(CheckpointCollection.Name)]
public class SpeculativeDecodeTests(CheckpointFixture checkpoint)
{
    /// <remarks>
    /// A prompt without an image leaves the decoder guessing, so the draft is wrong often: that is
    /// what exercises the rejections, which a legible page hardly ever does.
    /// </remarks>
    [Theory]
    [InlineData(new[] { 1, 2, 3, 4, 5 })]
    [InlineData(new[] { 100, 2000, 30000, 512 })]
    [InlineData(new[] { 93920, 811, 23 })]
    public void SequenceIsTheGreedyOne(int[] prompt)
    {
        checkpoint.RequireOrSkip();

        LanguageConfig language = ModelConfiguration.Load(CheckpointFixture.Directory!).Language;
        var decoder = new ErnieDecoder(checkpoint.Weights, language);
        Assert.SkipUnless(decoder.CanDraft, "This machine does not draft.");

        const int Length = 60;
        List<int> plain = Decode(decoder, language, prompt, Length, null);
        var speculative = new SpeculativeDecoder(decoder);
        List<int> drafted = Decode(decoder, language, prompt, Length, speculative);

        Assert.Equal(plain, drafted);
        Assert.InRange(speculative.Accepted, 1, speculative.Proposed);
    }

    private static List<int> Decode(
        ErnieDecoder decoder, LanguageConfig language, int[] prompt, int length, SpeculativeDecoder? speculative)
    {
        var options = new GenerationOptions { MaxNewTokens = length, StopOnRepetition = false };
        var loop = new LoopDetector(options);
        int width = language.HiddenSize;
        using KvCache cache = decoder.CreateCache(prompt.Length + 4);
        using Tensor hidden = Tensor.Rent(prompt.Length, width);
        decoder.Embed(prompt, hidden.Span);
        decoder.Forward(hidden.Memory, prompt.Length, PositionIds.Sequential(prompt.Length), cache);
        float[] logits = new float[language.VocabSize];
        decoder.Logits(hidden.Memory.Slice((prompt.Length - 1) * width, width), logits);

        var generated = new List<int>();
        using Tensor step = Tensor.Rent(1, width);
        while (true)
        {
            int token = TensorPrimitives.IndexOfMax(logits);
            if (token == language.EosTokenId)
            {
                return generated;
            }

            generated.Add(token);
            if (generated.Count >= length)
            {
                return generated;
            }

            int position = prompt.Length + generated.Count - 1;
            if (speculative is not null)
            {
                if (speculative.Step(cache, generated, position, logits, loop, options, language.EosTokenId)
                    != SpeculativeDecoder.Outcome.Continue)
                {
                    return generated;
                }

                Assert.Equal(prompt.Length + generated.Count, cache.Length);
                continue;
            }

            decoder.Embed([token], step.Span);
            decoder.Forward(step.Memory, 1, PositionIds.Sequential(1, position), cache);
            decoder.Logits(step.Memory, logits);
        }
    }
}

using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using PaddleOcrSharp.Imaging;
using PaddleOcrSharp.Models;
using PaddleOcrSharp.Pipeline;

namespace PaddleOcrSharp.Cli;

/// <summary>
/// End-to-end parse times over a directory of page images, warm, with the machine they were
/// measured on.
/// </summary>
/// <remarks>
/// The machine is measured first and recorded with the result, so a later run on another virtual
/// machine can tell how much of a difference is the hardware's (<c>--compare</c>). Every page is
/// parsed once untimed before the first round: that compiles the kernels, fills the buffer pools
/// with the sizes this set needs and settles the weights in the page cache.
/// </remarks>
public static class PagesBenchmark
{
    /// <summary>Runs <c>bench --pages</c>.</summary>
    public static async Task<int> RunAsync(CommandLine command, string directory)
    {
        PagesResult? earlier = command.Get("compare") is { } path
            ? JsonSerializer.Deserialize(await File.ReadAllTextAsync(path).ConfigureAwait(false), PagesJson.Default.PagesResult)
            : null;

        MachineProfile machine = MachineProfile.Measure(command.GetFloat("calibrate-seconds", 4f));
        Console.WriteLine(machine.Describe());
        if (earlier is not null)
        {
            Console.WriteLine();
            Console.WriteLine($"Compared with {command.Get("compare")}, whose machine was:");
            Console.WriteLine(earlier.Machine.Describe());
        }

        string[] only = (command.Get("only") ?? string.Empty)
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        string[] files =
        [
            .. Directory.EnumerateFiles(directory)
                .Where(file => Path.GetExtension(file).ToLowerInvariant() is ".png" or ".jpg" or ".jpeg")
                .Where(file => only.Length == 0
                    || only.Any(part => Path.GetFileName(file).Contains(part, StringComparison.OrdinalIgnoreCase)))
                .Order(StringComparer.Ordinal),
        ];

        if (files.Length == 0)
        {
            Console.Error.WriteLine($"No page images in '{directory}'.");
            return 2;
        }

        string modelDirectory = await ModelLocator.ResolveVLAsync(command, allowDownload: true).ConfigureAwait(false);
        string layoutDirectory = await ModelLocator.ResolveLayoutAsync(command, allowDownload: true).ConfigureAwait(false);
        DocumentParserOptions options = ParseCommand.OptionsFrom(
            command, useLayout: true, useOrientation: false, useUnwarping: false);

        using DocumentParser parser = DocumentParser.Load(
            modelDirectory, layoutDirectory, quantization: ModelLocator.QuantizationFrom(command));

        int rounds = Math.Max(1, command.GetInt("rounds", 3));
        int warmupPages = Math.Clamp(command.GetInt("warmup-pages", files.Length), 1, files.Length);
        var samples = new List<PageSample>[files.Length];
        var outputs = new string[files.Length];
        var images = new RgbImage[files.Length];
        for (int i = 0; i < files.Length; i++)
        {
            samples[i] = [];
            images[i] = ImageIO.Load(files[i]);
        }

        // Rounds go over the whole set rather than repeating a page, so a slow minute on a shared
        // host costs every page one sample instead of costing one page all of them.
        Console.WriteLine();
        for (int round = -1; round < rounds; round++)
        {
            double total = 0;
            for (int i = 0; i < (round < 0 ? warmupPages : files.Length); i++)
            {
                (PageSample sample, string markdown) = ParseOne(parser, images[i], options);
                total += sample.Seconds;
                if (round >= 0)
                {
                    samples[i].Add(sample);
                }

                if (outputs[i] is { } previous && previous != markdown)
                {
                    Console.WriteLine($"  {Path.GetFileName(files[i])}: output differs between rounds");
                }

                outputs[i] = markdown;
            }

            Console.WriteLine($"{(round < 0 ? "warm-up" : $"round {round + 1}")}: {total:F2}s");
        }

        if (command.Get("output-dir") is { } outputDirectory)
        {
            Directory.CreateDirectory(outputDirectory);
            for (int i = 0; i < files.Length; i++)
            {
                await File.WriteAllTextAsync(
                    Path.Combine(outputDirectory, Path.GetFileNameWithoutExtension(files[i]) + ".md"), outputs[i])
                    .ConfigureAwait(false);
            }
        }

        var result = new PagesResult(
            machine,
            [
                .. files.Select((file, i) => new PageResult(
                    Path.GetFileNameWithoutExtension(file),
                    samples[i].MinBy(sample => sample.Seconds)!,
                    [.. samples[i].Select(sample => sample.Seconds)],
                    Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(outputs[i])))[..12])),
            ]);

        Print(result, earlier);

        if (command.Get("results") is { } resultsPath)
        {
            await File.WriteAllTextAsync(
                resultsPath, JsonSerializer.Serialize(result, PagesJson.Default.PagesResult)).ConfigureAwait(false);
        }

        foreach (RgbImage image in images)
        {
            image.Dispose();
        }

        return 0;
    }

    private static (PageSample Sample, string Markdown) ParseOne(
        DocumentParser parser, RgbImage image, DocumentParserOptions options)
    {
        var profile = new RecognitionProfile();
        var stages = new PageProfile();
        long allocated = GC.GetTotalAllocatedBytes(precise: true);
        var clock = Stopwatch.StartNew();
        ParsedPage page = parser.Parse(image, options with { Profile = profile, StageProfile = stages });
        string markdown = page.ToMarkdown(options.MarkdownSettings);
        double seconds = clock.Elapsed.TotalSeconds;
        allocated = GC.GetTotalAllocatedBytes(precise: true) - allocated;

        IReadOnlyList<RecognitionRecord> records = profile.Records;
        return (
            new PageSample(
                seconds,
                stages.Stages.FirstOrDefault(stage => stage.Stage == "layout").Elapsed.TotalSeconds,
                records.Sum(record => record.Vision.TotalSeconds),
                records.Sum(record => record.Prefill.TotalSeconds),
                records.Sum(record => record.Decode.TotalSeconds),
                records.Count,
                records.Sum(record => record.Patches),
                records.Sum(record => record.GeneratedTokens),
                allocated / (double)(1L << 20)),
            markdown);
    }

    private static void Print(PagesResult result, PagesResult? earlier)
    {
        Console.WriteLine();
        Console.WriteLine(
            $"{"page",-24}{"best",8}{"spread",8}{"layout",8}{"vision",8}{"prefill",8}{"decode",8}"
            + $"{"blocks",7}{"patches",8}{"tokens",7}{"MiB",6}  {"output",-12}{(earlier is null ? string.Empty : "  earlier  speed-up")}");

        double sum = 0, before = 0;
        bool complete = true;
        foreach (PageResult page in result.Pages)
        {
            PageSample best = page.Best;
            string tail = string.Empty;
            if (earlier?.Pages.FirstOrDefault(other => other.Name == page.Name) is { } old)
            {
                before += old.Best.Seconds;
                tail = $"{old.Best.Seconds,8:F2}s{old.Best.Seconds / best.Seconds,8:F2}x"
                    + (old.Output == page.Output ? string.Empty : "  output differs");
            }
            else
            {
                complete = false;
            }

            sum += best.Seconds;
            Console.WriteLine(
                $"{page.Name,-24}{best.Seconds,7:F2}s{Spread(page.Samples),7:F1}%{best.Layout,7:F2}s{best.Vision,7:F2}s"
                + $"{best.Prefill,7:F2}s{best.Decode,7:F2}s{best.Blocks,7}{best.Patches,8}{best.Tokens,7}"
                + $"{best.AllocatedMiB,6:F0}  {page.Output}{tail}");
        }

        Console.WriteLine(
            $"{"total",-24}{sum,7:F2}s{string.Empty,8}{result.Pages.Sum(p => p.Best.Layout),7:F2}s"
            + $"{result.Pages.Sum(p => p.Best.Vision),7:F2}s{result.Pages.Sum(p => p.Best.Prefill),7:F2}s"
            + $"{result.Pages.Sum(p => p.Best.Decode),7:F2}s{result.Pages.Sum(p => p.Best.Blocks),7}"
            + $"{result.Pages.Sum(p => p.Best.Patches),8}{result.Pages.Sum(p => p.Best.Tokens),7}"
            + (earlier is not null && complete ? $"{string.Empty,20}{before,8:F2}s{before / sum,8:F2}x" : string.Empty));
        Console.WriteLine($"{sum / result.Pages.Length:F2} s/page, best of {result.Pages[0].Samples.Length}, warm");
    }

    private static double Spread(double[] samples) => (samples.Max() - samples.Min()) / samples.Min() * 100;
}

/// <summary>One timed parse of one page; times in seconds.</summary>
internal sealed record PageSample(
    double Seconds,
    double Layout,
    double Vision,
    double Prefill,
    double Decode,
    int Blocks,
    int Patches,
    int Tokens,
    double AllocatedMiB);

/// <summary>A page's best sample, every sample's time, and a hash of its markdown.</summary>
internal sealed record PageResult(string Name, PageSample Best, double[] Samples, string Output);

/// <summary>What <c>--results</c> writes and <c>--compare</c> reads.</summary>
internal sealed record PagesResult(MachineProfile Machine, PageResult[] Pages);

[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(PagesResult))]
internal sealed partial class PagesJson : JsonSerializerContext;

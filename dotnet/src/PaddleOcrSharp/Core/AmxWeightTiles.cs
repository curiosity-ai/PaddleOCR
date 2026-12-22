using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PaddleOcrSharp.Core;

/// <summary>A bfloat16 weight matrix copied into the order the AMX kernels read it.</summary>
/// <remarks>
/// A decode step reads every weight of the decoder once, from memory. Where the weights lie row by row
/// a tile is thirty-two bfloat16s from each of sixteen rows kilobytes apart: sixteen streams on as many
/// pages, more than the prefetcher follows. Here a block of thirty-two rows is one sequential
/// run of tiles, the two of each step side by side and the last step and the last block completed with
/// zeros. It moves data and changes no arithmetic.
/// </remarks>
internal sealed unsafe class AmxWeightTiles(WeightMatrix source)
{
    private const int BlockRows = 32;

    private const int StepWidth = 32;

    private readonly WeightMatrix _source = source;
    private volatile byte[]? _tiles;

    /// <summary>Steps of a block, the partial one included.</summary>
    internal int Steps { get; } = (source.Cols + StepWidth - 1) / StepWidth;

    /// <summary>Bytes from one block of thirty-two rows to the next.</summary>
    internal long BlockBytes => Steps * 2L * AmxKernels.TileBytes;

    /// <summary>The first tile of a block. The copy is made on first use, and is pinned.</summary>
    internal byte* Block(int block)
    {
        byte[] tiles = _tiles ?? Build();
        byte* start = (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(tiles));
        return (byte*)(((nint)start + 63) & ~63) + (block * BlockBytes);
    }

    /// <summary>Makes the copy if there is none yet; safe to call from several threads.</summary>
    internal byte[] Build()
    {
        lock (this)
        {
            if (_tiles is { } existing)
            {
                return existing;
            }

            int blocks = (_source.Rows + BlockRows - 1) / BlockRows;
            byte[] tiles = GC.AllocateUninitializedArray<byte>(checked((int)((blocks * BlockBytes) + 63)), pinned: true);
            HugePages.Advise(tiles);
            byte* start = (byte*)(((nint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(tiles)) + 63) & ~63);
            Fill(start, blocks);
            _tiles = tiles;
            return tiles;
        }
    }

    // The lambda lives in its own method, as everywhere in the GEMM.
    private void Fill(byte* start, int blocks) =>
        Parallelism.For(blocks, block => FillBlock((ushort*)(start + (block * BlockBytes)), block * BlockRows));

    private void FillBlock(ushort* target, int firstRow)
    {
        new Span<byte>(target, (int)BlockBytes).Clear();
        ReadOnlySpan<ushort> weights = _source.BFloat16Values;
        int cols = _source.Cols;
        for (int r = 0; r < Math.Min(BlockRows, _source.Rows - firstRow); r++)
        {
            ReadOnlySpan<ushort> row = weights.Slice((firstRow + r) * cols, cols);
            for (int step = 0; step < Steps; step++)
            {
                int at = step * StepWidth;
                ReadOnlySpan<ushort> piece = row.Slice(at, Math.Min(StepWidth, cols - at));
                piece.CopyTo(new Span<ushort>(target + ((step * BlockRows) + r) * StepWidth, StepWidth));
            }
        }
    }
}

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace PaddleOcrSharp.Core;

/// <summary>Asks Linux to back large buffers with 2 MiB pages.</summary>
/// <remarks>
/// The models' matrices are walked down their columns, a tile at a time, and a row of the vision
/// tower's MLP is seventeen kilobytes: on 4 KiB pages every row of a tile is another page. Most
/// distributions leave transparent huge pages to be asked for (<c>madvise</c>), and the runtime does not
/// ask. It is advice: where it is refused, or the pages are already in use, nothing changes but speed.
/// <c>PADDLEOCR_SHARP_HUGE_PAGES=off</c> turns it off.
/// </remarks>
internal static unsafe class HugePages
{
    private const long PageBytes = 2 << 20;

    private static readonly bool Enabled = OperatingSystem.IsLinux()
        && !string.Equals(
            Environment.GetEnvironmentVariable("PADDLEOCR_SHARP_HUGE_PAGES"), "off", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// Advises the whole huge pages inside an array. Only arrays of the large-object heap can hold
    /// one, and those do not move.
    /// </summary>
    internal static void Advise<T>(T[] array)
        where T : unmanaged
    {
        long bytes = array.LongLength * sizeof(T);
        if (Enabled && bytes >= 2 * PageBytes)
        {
            Advise((nint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(array)), bytes);
        }
    }

    private static void Advise(nint start, long bytes)
    {
        const int HugePage = 14;
        nint first = (nint)((start + PageBytes - 1) & ~(PageBytes - 1));
        long length = (start + bytes - first) & ~(PageBytes - 1);
        if (length > 0)
        {
            _ = Native.Advise((void*)first, (nuint)length, HugePage);
        }
    }

    private static class Native
    {
        [DllImport("libc", EntryPoint = "madvise")]
        internal static extern int Advise(void* address, nuint length, int advice);
    }
}

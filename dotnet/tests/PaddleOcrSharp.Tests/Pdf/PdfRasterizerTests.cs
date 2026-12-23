using System.Text;
using PaddleOcrSharp.Imaging;
using PaddleOcrSharp.Pdf;
using XRay.Pdf;
using XRay.Pdf.Security;

namespace PaddleOcrSharp.Tests.Pdf;

/// <summary>Pages come out at the size, the way up and in the colours the PDF says.</summary>
public class PdfRasterizerTests
{
    // 100 x 50 points: red in the left half, nothing in the right one.
    private const string LeftHalfRed = "1 0 0 rg 0 0 50 50 re f";

    [Fact]
    public void APageIsDrawnOnWhiteAtTheRequestedResolution()
    {
        using RgbImage page = Assert.Single(PdfRasterizer.Render(Document("", LeftHalfRed), dpi: 144));

        Assert.Equal((200, 100), (page.Width, page.Height));
        Assert.Equal([255, 0, 0], Pixel(page, 50, 50));
        Assert.Equal([255, 255, 255], Pixel(page, 150, 50));
    }

    [Fact]
    public void ARotatedPageIsTurned()
    {
        using RgbImage page = Assert.Single(PdfRasterizer.Render(Document("/Rotate 90", LeftHalfRed), dpi: 72));

        Assert.Equal((50, 100), (page.Width, page.Height));
        Assert.Equal([255, 0, 0], Pixel(page, 25, 25));
        Assert.Equal([255, 255, 255], Pixel(page, 25, 75));
    }

    [Fact]
    public void OnlyTheCropBoxIsDrawn()
    {
        using RgbImage page = Assert.Single(PdfRasterizer.Render(Document("/CropBox [40 0 100 50]", LeftHalfRed), dpi: 72));

        Assert.Equal((60, 50), (page.Width, page.Height));
        Assert.Equal([255, 0, 0], Pixel(page, 5, 25));
        Assert.Equal([255, 255, 255], Pixel(page, 15, 25));
    }

    [Fact]
    public void ThePixelBudgetLowersTheResolution()
    {
        byte[] pdf = Document("", LeftHalfRed);

        using RgbImage held = Assert.Single(PdfRasterizer.Render(pdf, dpi: 720, maxPagePixels: 20_000));
        using RgbImage free = Assert.Single(PdfRasterizer.Render(pdf, dpi: 720, maxPagePixels: 0));

        Assert.InRange(held.Width * held.Height, 15_000, 20_000);
        Assert.Equal((1000, 500), (free.Width, free.Height));
    }

    [Fact]
    public void PagesAreCountedAndCapped()
    {
        byte[] pdf = Document("", LeftHalfRed, "", "");
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, pdf);
            Assert.Equal(3, PdfRasterizer.GetPageCount(path));
        }
        finally
        {
            File.Delete(path);
        }

        List<RgbImage> pages = PdfRasterizer.Render(pdf, maxPages: 2).ToList();
        Assert.Equal(2, pages.Count);
        pages.ForEach(page => page.Dispose());
    }

    [Fact]
    public void AnEncryptedDocumentNeedsItsPassword()
    {
        byte[] pdf = Encrypted("secret");

        Assert.Throws<PdfPasswordException>(() => PdfRasterizer.Render(pdf).ToList());
        Assert.Throws<PdfPasswordException>(() => PdfRasterizer.Render(pdf, password: "wrong").ToList());

        using RgbImage page = Assert.Single(PdfRasterizer.Render(pdf, dpi: 72, password: "secret"));
        Assert.Equal([255, 0, 0], Pixel(page, 25, 25));
    }

    private static byte[] Pixel(RgbImage image, int x, int y) => image.Row(y).Slice(x * 3, 3).ToArray();

    private static byte[] Encrypted(string password)
    {
        using PdfDocument document = new PdfEngine().Open(Document("", LeftHalfRed));
        using var stream = new MemoryStream();
        document.Save(stream, new PdfSaveOptions { Encryption = new PdfEncryptionOptions(password, "owner") });
        return stream.ToArray();
    }

    private static byte[] Document(string pageEntries, params string[] contents)
    {
        var objects = new List<string>
        {
            "<< /Type /Catalog /Pages 2 0 R >>",
            $"<< /Type /Pages /Count {contents.Length} /Kids [{string.Join(' ', contents.Select((_, i) => $"{3 + (i * 2)} 0 R"))}] >>",
        };
        foreach (string content in contents)
        {
            objects.Add($"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] {pageEntries} /Contents {objects.Count + 2} 0 R >>");
            objects.Add($"<< /Length {content.Length} >>\nstream\n{content}\nendstream");
        }

        var pdf = new StringBuilder("%PDF-1.7\n");
        var offsets = new List<int>();
        for (int i = 0; i < objects.Count; i++)
        {
            offsets.Add(pdf.Length);
            pdf.Append($"{i + 1} 0 obj\n{objects[i]}\nendobj\n");
        }

        int xref = pdf.Length;
        pdf.Append($"xref\n0 {objects.Count + 1}\n0000000000 65535 f \n");
        offsets.ForEach(offset => pdf.Append($"{offset:D10} 00000 n \n"));
        pdf.Append($"trailer\n<< /Size {objects.Count + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n");
        return Encoding.ASCII.GetBytes(pdf.ToString());
    }
}

using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;

namespace IrodoriTts.Server.Voicevox;

/// <summary>
/// A minimal PNG writer (8-bit RGB) and the generated character icons used when a voice has no picture of its own.
/// </summary>
internal static class PngImage
{
    /// <summary>Encode <paramref name="rgb"/> (width * height * 3 bytes, row by row) as a PNG file.</summary>
    public static byte[] Encode(int width, int height, ReadOnlySpan<byte> rgb)
    {
        if (rgb.Length != width * height * 3) throw new ArgumentException("rgb must hold width * height * 3 bytes.", nameof(rgb));
        using var output = new MemoryStream();
        output.Write([0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A]);

        Span<byte> header = stackalloc byte[13];
        BinaryPrimitives.WriteInt32BigEndian(header, width);
        BinaryPrimitives.WriteInt32BigEndian(header[4..], height);
        header[8] = 8;   // bit depth
        header[9] = 2;   // colour type: RGB
        header[10] = 0;  // deflate
        header[11] = 0;  // adaptive filtering
        header[12] = 0;  // no interlace
        WriteChunk(output, "IHDR", header);

        using (var raw = new MemoryStream())
        {
            using (var z = new ZLibStream(raw, CompressionLevel.Optimal, leaveOpen: true))
            {
                for (int y = 0; y < height; y++)
                {
                    z.WriteByte(0);  // filter: none
                    z.Write(rgb.Slice(y * width * 3, width * 3));
                }
            }
            WriteChunk(output, "IDAT", raw.ToArray());
        }
        WriteChunk(output, "IEND", ReadOnlySpan<byte>.Empty);
        return output.ToArray();
    }

    private static void WriteChunk(Stream s, string type, ReadOnlySpan<byte> data)
    {
        Span<byte> length = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(length, data.Length);
        s.Write(length);
        var typeBytes = Encoding.ASCII.GetBytes(type);
        s.Write(typeBytes);
        s.Write(data);
        uint crc = Crc32(Crc32(0xFFFFFFFFu, typeBytes), data) ^ 0xFFFFFFFFu;
        Span<byte> crcBytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crcBytes, crc);
        s.Write(crcBytes);
    }

    private static readonly uint[] CrcTable = Enumerable.Range(0, 256).Select(n =>
    {
        uint c = (uint)n;
        for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        return c;
    }).ToArray();

    private static uint Crc32(uint crc, ReadOnlySpan<byte> data)
    {
        foreach (byte b in data) crc = CrcTable[(crc ^ b) & 0xFF] ^ (crc >> 8);
        return crc;
    }

    /// <summary>
    /// A square icon for a voice: a soft colour circle with a sound-wave mark, the colour and the wave taken from
    /// <paramref name="seed"/> so every voice keeps its own look.
    /// </summary>
    public static byte[] VoiceIcon(uint seed, int size = 256)
    {
        double hue = seed % 360;
        var (br, bg, bb) = Hsv(hue, 0.18, 0.98);   // background
        var (cr, cg, cb) = Hsv(hue, 0.55, 0.88);   // circle
        var rgb = new byte[size * size * 3];
        double c = (size - 1) / 2.0, radius = size * 0.44;
        int bars = 5;
        double barWidth = size * 0.06, gap = size * 0.035;
        double total = bars * barWidth + (bars - 1) * gap, left = c - total / 2;
        var heights = new double[bars];
        for (int i = 0; i < bars; i++)
        {
            uint h = (seed >> (i * 5)) & 31;
            double centre = 1 - Math.Abs(i - (bars - 1) / 2.0) / bars;   // taller in the middle
            heights[i] = size * (0.12 + 0.30 * centre * (0.55 + h / 70.0));
        }
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                double dx = x - c, dy = y - c;
                double d = Math.Sqrt(dx * dx + dy * dy);
                // Anti-aliased edge of the circle.
                double inCircle = Math.Clamp(radius - d + 0.5, 0, 1);
                double r = br + (cr - br) * inCircle, g = bg + (cg - bg) * inCircle, b = bb + (cb - bb) * inCircle;
                double white = 0;
                for (int i = 0; i < bars; i++)
                {
                    double x0 = left + i * (barWidth + gap), half = heights[i] / 2;
                    // Rounded bar: a capsule from (cx, c - half) to (cx, c + half).
                    double cx = x0 + barWidth / 2, rad = barWidth / 2;
                    double py = Math.Clamp(y, c - half + rad, c + half - rad);
                    double dist = Math.Sqrt((x - cx) * (x - cx) + (y - py) * (y - py));
                    white = Math.Max(white, Math.Clamp(rad - dist + 0.5, 0, 1));
                }
                white *= inCircle;
                r += (255 - r) * white;
                g += (255 - g) * white;
                b += (255 - b) * white;
                int p = (y * size + x) * 3;
                rgb[p] = (byte)Math.Round(r);
                rgb[p + 1] = (byte)Math.Round(g);
                rgb[p + 2] = (byte)Math.Round(b);
            }
        }
        return Encode(size, size, rgb);
    }

    private static (double R, double G, double B) Hsv(double h, double s, double v)
    {
        double c = v * s, x = c * (1 - Math.Abs(h / 60 % 2 - 1)), m = v - c;
        var (r, g, b) = (h / 60) switch
        {
            < 1 => (c, x, 0.0),
            < 2 => (x, c, 0.0),
            < 3 => (0.0, c, x),
            < 4 => (0.0, x, c),
            < 5 => (x, 0.0, c),
            _ => (c, 0.0, x),
        };
        return ((r + m) * 255, (g + m) * 255, (b + m) * 255);
    }
}

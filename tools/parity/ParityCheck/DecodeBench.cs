using IrodoriTts.Codec;
using TorchSharp;
using static TorchSharp.torch;

/// <summary>
/// Times the DACVAE decoder on the CPU for a range of intra-op thread counts, with the fused CPU Snake and with
/// the LibTorch operations, and compares their output.
/// </summary>
static class DecodeBench
{
    /// <summary>ConvTranspose1d (kernel 2s, stride s) against its polyphase Conv1d form at the decoder's shapes.</summary>
    public static void ConvTranspose(int frames)
    {
        using var inference = torch.inference_mode();
        long len = frames;
        int cin = 1536;
        foreach (int s in new[] { 12, 10, 8, 2 })
        {
            int cout = cin / 2;
            using var scope = torch.NewDisposeScope();
            var x = torch.randn(1, cin, len);
            var w = torch.randn(cin, cout, 2 * s) * 0.01;
            var b = torch.randn(cout);
            int pad = (s + 1) / 2, outPad = s % 2;
            // Polyphase weight (s * C_out, C_in, 2): tap 0 on x[q - 1] uses kernel index r + s, tap 1 on x[q] uses r.
            var wc = torch.stack(new[] { w[.., .., s..].permute(2, 1, 0), w[.., .., ..s].permute(2, 1, 0) }, -1).reshape(s * cout, cin, 2).contiguous();
            var bc = b.repeat(s);
            Tensor Transposed() => nn.functional.conv_transpose1d(x, w, b, stride: s, padding: pad, output_padding: outPad);
            Tensor Polyphase()
            {
                var y = nn.functional.conv1d(x, wc, bc, padding: 1);
                y = y.reshape(1, s, cout, len + 1).permute(0, 2, 3, 1).reshape(1, cout, (len + 1) * s);
                long nOut = (len + 1) * s - 2 * pad + outPad;
                return y[.., .., pad..(int)(pad + nOut)].contiguous();
            }
            double Time(Func<Tensor> f)
            {
                f().Dispose();
                var best = double.MaxValue;
                for (int i = 0; i < 3; i++)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    f().Dispose();
                    best = Math.Min(best, sw.Elapsed.TotalSeconds);
                }
                return best;
            }
            var a = Transposed();
            var p = Polyphase();
            Console.WriteLine($"stride {s,2} ({cin}->{cout}, {len} -> {a.shape[2]}): conv_transpose {Time(Transposed):F3}s  polyphase {Time(Polyphase):F3}s  max diff {(a - p).abs().max().item<float>():E2}");
            len = a.shape[2];
            cin = cout;
        }
    }

    /// <summary>The residual units' convolutions (kernel 7 with dilation 1 / 3 / 9, then kernel 1) at each decoder stage.</summary>
    public static void ResidualConvs(int frames)
    {
        using var inference = torch.inference_mode();
        double total = 0;
        foreach (var (c, len) in new[] { (768, frames * 12L), (384, frames * 120L), (192, frames * 960L), (96, frames * 1920L) })
        {
            using var scope = torch.NewDisposeScope();
            var x = torch.randn(1, c, len);
            var w7 = torch.randn(c, c, 7) * 0.01;
            var w1 = torch.randn(c, c, 1) * 0.01;
            var b = torch.randn(c);
            double Time(Func<Tensor> f)
            {
                f().Dispose();
                var best = double.MaxValue;
                for (int i = 0; i < 3; i++)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    f().Dispose();
                    best = Math.Min(best, sw.Elapsed.TotalSeconds);
                }
                return best;
            }
            var parts = new List<string>();
            double stage = 0;
            foreach (int d in new[] { 1, 3, 9 })
            {
                double t7 = Time(() => nn.functional.conv1d(x, w7, b, padding: 3 * d, dilation: d));
                double t1 = Time(() => nn.functional.conv1d(x, w1, b));
                double tAdd = Time(() => x + x);
                parts.Add($"d{d}: k7 {t7:F3} k1 {t1:F3} add {tAdd:F3}");
                stage += t7 + t1 + tAdd;
            }
            double gflop = 3 * 2.0 * c * c * (7 + 1) * len / 1e9;
            Console.WriteLine($"C={c,4} T={len,7}: {string.Join(" | ", parts)}  stage {stage:F2}s ({gflop / stage:F0} GFLOP/s)");
            total += stage;
        }
        Console.WriteLine($"residual units total {total:F2}s");
    }

    public static void Run(string weights, int frames, string threadList)
    {
        using var codec = DacVaeCodec.Load(weights, torch.CPU);
        using var latent = torch.randn(new long[] { 1, frames, codec.LatentDim }, generator: new torch.Generator(0));
        Console.WriteLine($"frames {frames} ({frames * codec.HopLength / (double)codec.SampleRate:F2}s audio), default threads {torch.get_num_threads()}");
        using var inference = torch.inference_mode();
        foreach (var t in threadList.Split(',').Select(int.Parse))
        {
            if (t > 0) torch.set_num_threads(t);
            foreach (var fused in new[] { false, true })
            {
                Snake1d.UseFusedCpu = fused;
                using (var w = codec.DecodeLatent(latent)) { }
                var times = new List<double>();
                var proc = System.Diagnostics.Process.GetCurrentProcess();
                proc.Refresh();
                var user0 = proc.UserProcessorTime;
                var kernel0 = proc.PrivilegedProcessorTime;
                for (int i = 0; i < 3; i++)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    using (var a = codec.DecodeLatent(latent)) { }
                    times.Add(sw.Elapsed.TotalSeconds);
                }
                proc.Refresh();
                double user = (proc.UserProcessorTime - user0).TotalSeconds / 3;
                double kernel = (proc.PrivilegedProcessorTime - kernel0).TotalSeconds / 3;
                Console.WriteLine($"threads {torch.get_num_threads()} snake {(fused ? "fused " : "libtorch")}: best {times.Min():F2}s ({string.Join(", ", times.Select(x => x.ToString("F2")))})  cpu per decode: user {user:F1}s kernel {kernel:F1}s");
            }
        }
        Snake1d.UseFusedCpu = false;
        using var reference = codec.DecodeLatent(latent);
        Snake1d.UseFusedCpu = true;
        using var fusedOut = codec.DecodeLatent(latent);
        using var err = fusedOut - reference;
        double snr = 10 * Math.Log10(reference.pow(2).sum().item<float>() / err.pow(2).sum().item<float>());
        Console.WriteLine($"fused vs libtorch: max abs {err.abs().max().item<float>():E3}, SNR {snr:F1} dB");
    }
}

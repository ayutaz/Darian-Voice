// Console check of DarianVoice.cs against a built native plugin.
//
//   dotnet run --project bindings/unity/tests -- SYMBOLS.txt OUT_DIR [--plugin PATH] [--seed N] [--repeat N]
//
// For every line of SYMBOLS.txt it writes OUT_DIR/<index>.f32 (float32 little
// endian, 24 kHz mono) and the median synthesis time. It also checks struct
// sizes, default options, error codes and messages, Dispose, and concurrent
// calls from several threads. Prints one JSON object; exit code 0 = all passed.
// Builds on .NET (NativeLibrary resolver for --plugin) and on Mono (put the
// plugin next to the executable or on DYLD_LIBRARY_PATH).

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;

namespace Darian.Tests
{
    public static class Program
    {
        private static readonly List<string> Failures = new List<string>();

        private static void Check(bool ok, string what)
        {
            if (!ok)
                Failures.Add(what);
        }

        private static int ExpectError(DarianVoice voice, string symbols, SynthesisOptions o)
        {
            try
            {
                voice.Synthesize(symbols, o);
            }
            catch (DarianException e)
            {
                Check(e.Message.Length > 0, "empty message for " + e.Status);
                return e.Status;
            }
            return 0;
        }

        public static int Main(string[] args)
        {
            string plugin = null;
            uint? seed = null;
            int repeat = 5;
            var positional = new List<string>();
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--plugin") plugin = args[++i];
                else if (args[i] == "--seed") seed = uint.Parse(args[++i], CultureInfo.InvariantCulture);
                else if (args[i] == "--repeat") repeat = int.Parse(args[++i], CultureInfo.InvariantCulture);
                else positional.Add(args[i]);
            }
            if (positional.Count != 2)
            {
                Console.Error.WriteLine("usage: SYMBOLS.txt OUT_DIR [--plugin PATH] [--seed N] [--repeat N]");
                return 2;
            }
#if NET5_0_OR_GREATER
            if (plugin != null)
            {
                string path = Path.GetFullPath(plugin);
                NativeLibrary.SetDllImportResolver(typeof(DarianVoice).Assembly, (name, asm, search) =>
                    name == DarianNative.Library ? NativeLibrary.Load(path) : IntPtr.Zero);
            }
#else
            if (plugin != null)
                Console.Error.WriteLine("--plugin needs .NET 5+; on Mono place the plugin next to the executable");
#endif
            string[] lines = File.ReadAllLines(positional[0], Encoding.UTF8).Where(l => l.Trim().Length > 0).ToArray();
            string outDir = positional[1];
            Directory.CreateDirectory(outDir);

            Check(Marshal.SizeOf(typeof(DarianNative.Options)) == 24, "sizeof(darian_options) != 24");
            Check(Marshal.SizeOf(typeof(DarianNative.Audio)) == 2 * IntPtr.Size, "sizeof(darian_audio) != 2 pointers");

            SynthesisOptions options = DarianVoice.DefaultOptions();
            Check(options.Speed == 1.0 && options.Pause == 1.0 && options.FeatureSet == -1, "default options");
            if (seed.HasValue)
                options.Seed = seed.Value;

            var items = new List<string>();
            var first = new List<float[]>();
            using (var voice = new DarianVoice())
            {
                for (int i = 0; i < lines.Length; i++)
                {
                    float[] samples = voice.Synthesize(lines[i], options); // warm-up and the result
                    first.Add(samples);
                    var times = new List<double>();
                    for (int r = 0; r < repeat; r++)
                    {
                        var watch = Stopwatch.StartNew();
                        float[] again = voice.Synthesize(lines[i], options);
                        times.Add(watch.Elapsed.TotalMilliseconds);
                        Check(again.SequenceEqual(samples), "line " + i + " not deterministic");
                    }
                    times.Sort();
                    double median = times.Count > 0 ? times[times.Count / 2] : double.NaN;
                    var bytes = new byte[samples.Length * 4];
                    Buffer.BlockCopy(samples, 0, bytes, 0, bytes.Length); // little endian hosts only
                    File.WriteAllBytes(Path.Combine(outDir, i + ".f32"), bytes);
                    Check(samples.Length > 0 && samples.Length % 256 == 0, "line " + i + " sample count");
                    Check(samples.All(x => !float.IsNaN(x) && Math.Abs(x) <= 0.8501f), "line " + i + " range");
                    // Concatenation: Mono's string.Format misreads "{2:F3}}}".
                    items.Add("{\"samples\":" + samples.Length.ToString(CultureInfo.InvariantCulture)
                        + ",\"audio_s\":" + (samples.Length / (double)DarianVoice.SampleRate).ToString("F3", CultureInfo.InvariantCulture)
                        + ",\"ms\":" + median.ToString("F3", CultureInfo.InvariantCulture) + "}");
                }

                // A different seed changes the noise, hence the samples.
                SynthesisOptions other = options;
                other.Seed = options.Seed + 1;
                Check(!voice.Synthesize(lines[0], other).SequenceEqual(first[0]), "seed has no effect");

                // Errors: codes and messages from darian_error_message.
                Check(ExpectError(voice, "^ x $", options) == DarianNative.ErrorSymbol, "unknown symbol");
                SynthesisOptions fast = options;
                fast.Speed = 9;
                Check(ExpectError(voice, lines[0], fast) == DarianNative.ErrorControl, "speed range");
                SynthesisOptions fset = options;
                fset.FeatureSet = 7;
                Check(ExpectError(voice, lines[0], fset) == DarianNative.ErrorFeatureSet, "fset range");
                Check(ExpectError(voice, string.Concat(Enumerable.Repeat("k a ", 400)), options) == DarianNative.ErrorLength,
                    "too many tokens");
                Check(DarianNative.Message(DarianNative.ErrorSymbol).Length > 0, "message");
                try
                {
                    voice.Synthesize(null, options);
                    Check(false, "null symbols accepted");
                }
                catch (ArgumentNullException)
                {
                }
                // Still usable after errors.
                Check(voice.Synthesize(lines[0], options).SequenceEqual(first[0]), "after errors");

                // Several threads and a second handle: the lock serializes them.
                using (var second = new DarianVoice())
                {
                    var tasks = Enumerable.Range(0, 8).Select(k => Task.Run(() =>
                        (k % 2 == 0 ? voice : second).Synthesize(lines[k % lines.Length], options))).ToArray();
                    Task.WaitAll(tasks);
                    for (int k = 0; k < tasks.Length; k++)
                        Check(tasks[k].Result.SequenceEqual(first[k % lines.Length]), "thread " + k);
                }
                Check(voice.Synthesize(lines[0], options).SequenceEqual(first[0]), "after second handle");
            }

            var disposed = new DarianVoice();
            disposed.Dispose();
            try
            {
                disposed.Synthesize(lines[0], options);
                Check(false, "synthesis after Dispose");
            }
            catch (ObjectDisposedException)
            {
            }

            string failures = string.Join(",", Failures.Select(f => "\"" + f.Replace("\"", "'") + "\""));
            Console.WriteLine(string.Format(CultureInfo.InvariantCulture,
                "{{\"runtime\":\"{0}\",\"pointer\":{1},\"seed\":{2},\"items\":[{3}],\"failures\":[{4}]}}",
                RuntimeInformation.FrameworkDescription, IntPtr.Size, options.Seed, string.Join(",", items), failures));
            return Failures.Count == 0 ? 0 : 1;
        }
    }
}

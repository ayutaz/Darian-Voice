// Editor-side check run by bindings/unity/tests/unity_batch.sh:
//   Unity -batchmode -nographics -projectPath P -executeMethod Darian.Tests.DarianBatchCheck.Run
// Loads the native plugin inside the Unity Editor, synthesizes each line of
// DARIAN_SYMBOLS into an AudioClip, reads the clip back and writes the raw
// samples as <index>.f32 to DARIAN_OUT. Exits 0 when every clip matches.

#if UNITY_EDITOR
using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace Darian.Tests
{
    public static class DarianBatchCheck
    {
        public static void Run()
        {
            int code = 1;
            try
            {
                string[] lines = File.ReadAllLines(Environment.GetEnvironmentVariable("DARIAN_SYMBOLS"))
                    .Where(l => l.Trim().Length > 0).ToArray();
                string outDir = Environment.GetEnvironmentVariable("DARIAN_OUT");
                Directory.CreateDirectory(outDir);
                SynthesisOptions options = DarianVoice.DefaultOptions();
                options.Seed = uint.Parse(Environment.GetEnvironmentVariable("DARIAN_SEED") ?? "73");
                bool ok = true;
                using (var voice = new DarianVoice())
                {
                    for (int i = 0; i < lines.Length; i++)
                    {
                        float[] samples = voice.Synthesize(lines[i], options);
                        AudioClip clip = voice.SynthesizeClip(lines[i], options, "darian" + i);
                        float[] back = new float[clip.samples];
                        clip.GetData(back, 0);
                        bool same = clip.frequency == DarianVoice.SampleRate && clip.channels == 1
                            && back.Length == samples.Length;
                        float maxDiff = 0f;
                        for (int k = 0; same && k < back.Length; k++)
                            maxDiff = Math.Max(maxDiff, Math.Abs(back[k] - samples[k]));
                        var bytes = new byte[samples.Length * 4];
                        Buffer.BlockCopy(samples, 0, bytes, 0, bytes.Length);
                        File.WriteAllBytes(Path.Combine(outDir, i + ".f32"), bytes);
                        Debug.Log("DARIAN_CLIP " + i + " samples=" + clip.samples + " frequency=" + clip.frequency
                            + " channels=" + clip.channels + " clip_vs_samples_max_abs=" + maxDiff);
                        ok &= same && maxDiff < 1e-4f;
                        UnityEngine.Object.DestroyImmediate(clip);
                    }
                    try
                    {
                        voice.Synthesize("^ x $", options);
                        ok = false;
                    }
                    catch (DarianException e)
                    {
                        Debug.Log("DARIAN_ERROR " + e.Status + " " + e.Message);
                        ok &= e.Status == DarianNative.ErrorSymbol;
                    }
                }
                Debug.Log("DARIAN_RESULT " + (ok ? "OK" : "FAIL") + " unity=" + Application.unityVersion);
                code = ok ? 0 : 1;
            }
            catch (Exception e)
            {
                Debug.LogError("DARIAN_RESULT FAIL " + e);
            }
            EditorApplication.Exit(code);
        }
    }
}
#endif

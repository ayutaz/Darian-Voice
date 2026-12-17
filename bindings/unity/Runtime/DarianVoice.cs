// P/Invoke wrapper for the Darian Japanese engine's C ABI (darian/darian_c.h).
//
// The native plugin embeds exactly one voice (build it with
// bindings/unity/build_plugin.sh). Input is a Japanese prosody symbol string
// such as "^ k o [ N n i ch i w a $"; text to symbols (Open JTalk) is not part
// of the plugin.
//
// Threading: the engine keeps its work buffers in static storage, so native
// calls are not reentrant. Every call into the library goes through one
// process-wide lock (DarianVoice.Gate), so instances may be used from any
// thread, but syntheses run one at a time. AudioClip creation must happen on
// Unity's main thread; Synthesize itself may run on a worker thread.
//
// The file compiles with C# 9 (Unity 2021.2+) and outside Unity (the
// AudioClip helpers are guarded by UNITY_5_3_OR_NEWER). It uses IntPtr in
// the native signatures (no SafeHandle marshalling), which works on Mono,
// IL2CPP and .NET.

using System;
using System.Runtime.InteropServices;
using System.Text;
#if UNITY_5_3_OR_NEWER
using UnityEngine;
#endif

namespace Darian
{
    /// <summary>Raw bindings for darian_c.h. Prefer <see cref="DarianVoice"/>.</summary>
    public static class DarianNative
    {
#if (UNITY_IOS || UNITY_TVOS || UNITY_WEBGL) && !UNITY_EDITOR
        public const string Library = "__Internal"; // statically linked
#else
        public const string Library = "darian_ja"; // libdarian_ja.dylib / .so, darian_ja.dll
#endif

        public const int SampleRate = 24000; // DARIAN_SAMPLE_RATE

        public const int Ok = 0;
        public const int ErrorSymbol = -1;
        public const int ErrorLength = -2;
        public const int ErrorFeatureSet = -3;
        public const int ErrorFrames = -4;
        public const int ErrorControl = -5;
        public const int ErrorMemory = -7;
        public const int ErrorArgument = -8;

        /// <summary>darian_options: double, double, uint32_t, int (24 bytes, no padding).</summary>
        [StructLayout(LayoutKind.Sequential)]
        public struct Options
        {
            public double Speed;
            public double Pause;
            public uint Seed;
            public int FeatureSet;
        }

        /// <summary>darian_audio: float*, int (16 bytes on 64-bit, 8 on 32-bit).</summary>
        [StructLayout(LayoutKind.Sequential)]
        public struct Audio
        {
            public IntPtr Samples;
            public int Count;
        }

        [DllImport(Library, EntryPoint = "darian_default_options", CallingConvention = CallingConvention.Cdecl)]
        public static extern void DefaultOptions(out Options options);

        [DllImport(Library, EntryPoint = "darian_create", CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr Create();

        // symbols: NUL-terminated UTF-8 bytes (marshalled by hand so that Mono on
        // Windows does not convert to the ANSI code page).
        [DllImport(Library, EntryPoint = "darian_synthesize_phonemes", CallingConvention = CallingConvention.Cdecl)]
        public static extern int SynthesizePhonemes(IntPtr engine, byte[] symbols, ref Options options, out Audio audio);

        [DllImport(Library, EntryPoint = "darian_free_audio", CallingConvention = CallingConvention.Cdecl)]
        public static extern void FreeAudio(ref Audio audio);

        [DllImport(Library, EntryPoint = "darian_destroy", CallingConvention = CallingConvention.Cdecl)]
        public static extern void Destroy(IntPtr engine);

        [DllImport(Library, EntryPoint = "darian_error_message", CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr ErrorMessage(int status);

        /// <summary>darian_error_message as a string (static UTF-8 text, never freed).</summary>
        public static string Message(int status)
        {
            IntPtr p = ErrorMessage(status);
            if (p == IntPtr.Zero)
                return "Darian error " + status;
            int n = 0;
            while (Marshal.ReadByte(p, n) != 0)
                n++;
            byte[] bytes = new byte[n];
            Marshal.Copy(p, bytes, 0, n);
            return Encoding.UTF8.GetString(bytes);
        }
    }

    /// <summary>Synthesis controls (see darian_options).</summary>
    public struct SynthesisOptions
    {
        /// <summary>0.5..2, 1 = trained rate.</summary>
        public double Speed;
        /// <summary>0..4, scales pauses and phrase boundaries.</summary>
        public double Pause;
        /// <summary>Vocoder noise seed; the same seed gives the same samples.</summary>
        public uint Seed;
        /// <summary>-1 = the voice's feature set, else 0 phone, 1 accent, 2 mora, 3 full.</summary>
        public int FeatureSet;

        internal DarianNative.Options ToNative()
        {
            DarianNative.Options o;
            o.Speed = Speed;
            o.Pause = Pause;
            o.Seed = Seed;
            o.FeatureSet = FeatureSet;
            return o;
        }
    }

    /// <summary>A failed darian_* call; <see cref="Status"/> is the C status code.</summary>
    public class DarianException : Exception
    {
        public int Status { get; }

        public DarianException(int status)
            : base(DarianNative.Message(status) + " (darian status " + status + ")")
        {
            Status = status;
        }
    }

    /// <summary>Engine handle; calls darian_destroy when released.</summary>
    public sealed class DarianEngineHandle : SafeHandle
    {
        public DarianEngineHandle(IntPtr engine) : base(IntPtr.Zero, true)
        {
            SetHandle(engine);
        }

        public override bool IsInvalid => handle == IntPtr.Zero;

        protected override bool ReleaseHandle()
        {
            lock (DarianVoice.Gate)
                DarianNative.Destroy(handle);
            return true;
        }
    }

    /// <summary>
    /// The voice embedded in the native plugin. All instances share it (one voice
    /// per process); disposing one only drops its reference.
    /// </summary>
    public sealed class DarianVoice : IDisposable
    {
        /// <summary>Serializes every native call (the engine is not reentrant).</summary>
        public static readonly object Gate = new object();

        public const int SampleRate = DarianNative.SampleRate;

        private readonly DarianEngineHandle engine;

        public DarianVoice()
        {
            IntPtr e;
            lock (Gate)
                e = DarianNative.Create();
            if (e == IntPtr.Zero)
                throw new DarianException(DarianNative.ErrorArgument);
            engine = new DarianEngineHandle(e);
        }

        /// <summary>Speed 1, pause 1, the seed and feature set built into the plugin.</summary>
        public static SynthesisOptions DefaultOptions()
        {
            DarianNative.Options o;
            lock (Gate)
                DarianNative.DefaultOptions(out o);
            SynthesisOptions s;
            s.Speed = o.Speed;
            s.Pause = o.Pause;
            s.Seed = o.Seed;
            s.FeatureSet = o.FeatureSet;
            return s;
        }

        /// <summary>Mono samples at 24 kHz, peak normalized to 0.85.</summary>
        public float[] Synthesize(string symbols)
        {
            return Synthesize(symbols, DefaultOptions());
        }

        /// <summary>Mono samples at 24 kHz. Throws <see cref="DarianException"/> on bad input.</summary>
        public float[] Synthesize(string symbols, SynthesisOptions options)
        {
            if (symbols == null)
                throw new ArgumentNullException(nameof(symbols));
            byte[] utf8 = new byte[Encoding.UTF8.GetByteCount(symbols) + 1];
            Encoding.UTF8.GetBytes(symbols, 0, symbols.Length, utf8, 0);
            DarianNative.Options o = options.ToNative();
            bool added = false;
            try
            {
                engine.DangerousAddRef(ref added); // throws ObjectDisposedException after Dispose
                lock (Gate)
                {
                    DarianNative.Audio audio;
                    int status = DarianNative.SynthesizePhonemes(engine.DangerousGetHandle(), utf8, ref o, out audio);
                    if (status != DarianNative.Ok)
                        throw new DarianException(status);
                    try
                    {
                        float[] samples = new float[audio.Count];
                        if (audio.Count > 0)
                            Marshal.Copy(audio.Samples, samples, 0, audio.Count);
                        return samples;
                    }
                    finally
                    {
                        DarianNative.FreeAudio(ref audio);
                    }
                }
            }
            finally
            {
                if (added)
                    engine.DangerousRelease();
            }
        }

#if UNITY_5_3_OR_NEWER
        /// <summary>Synthesize into a new AudioClip. Call on the main thread.</summary>
        public AudioClip SynthesizeClip(string symbols, string name = "darian")
        {
            return ToAudioClip(Synthesize(symbols), name);
        }

        /// <summary>Synthesize into a new AudioClip. Call on the main thread.</summary>
        public AudioClip SynthesizeClip(string symbols, SynthesisOptions options, string name = "darian")
        {
            return ToAudioClip(Synthesize(symbols, options), name);
        }

        /// <summary>Wrap 24 kHz mono samples (e.g. from a worker thread) in an AudioClip. Main thread only.</summary>
        public static AudioClip ToAudioClip(float[] samples, string name = "darian")
        {
            if (samples == null)
                throw new ArgumentNullException(nameof(samples));
            AudioClip clip = AudioClip.Create(name, Math.Max(1, samples.Length), 1, SampleRate, false);
            if (samples.Length > 0)
                clip.SetData(samples, 0);
            return clip;
        }
#endif

        public void Dispose()
        {
            engine.Dispose();
        }
    }
}

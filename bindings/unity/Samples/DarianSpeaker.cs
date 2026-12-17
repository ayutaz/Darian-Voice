// Minimal Unity sample: speak a prosody symbol string on Start.
//
// Put DarianVoice.cs and the native plugin (libdarian_ja.dylib on macOS) under
// Assets/Plugins/, add this component to a GameObject and press Play.
// Symbols come from `python -m darian_jp.g2p --text "..." --json` (.symbols).

#if UNITY_5_3_OR_NEWER
using System.Threading.Tasks;
using UnityEngine;

namespace Darian.Samples
{
    [RequireComponent(typeof(AudioSource))]
    public class DarianSpeaker : MonoBehaviour
    {
        [TextArea]
        public string symbols = "^ k o [ N n i ch i w a _ ky o ] o w a # i [ i t e N k i d e s U n e $";

        [Range(0.5f, 2f)] public float speed = 1f;
        [Range(0f, 4f)] public float pause = 1f;
        public bool useSeed;
        public uint seed = 73;
        [Tooltip("Synthesize on a worker thread instead of blocking Start.")]
        public bool background;

        private DarianVoice voice;

        private async void Start()
        {
            voice = new DarianVoice();
            SynthesisOptions options = DarianVoice.DefaultOptions();
            options.Speed = speed;
            options.Pause = pause;
            if (useSeed)
                options.Seed = seed;
            try
            {
                string text = symbols;
                float[] samples = background
                    ? await Task.Run(() => voice.Synthesize(text, options)) // native call off the main thread
                    : voice.Synthesize(text, options);
                // AudioClip and AudioSource are main-thread APIs (await resumes on it).
                AudioSource source = GetComponent<AudioSource>();
                source.clip = DarianVoice.ToAudioClip(samples, "darian");
                source.Play();
                Debug.Log($"Darian: {samples.Length / (float)DarianVoice.SampleRate:F2} s of audio");
            }
            catch (DarianException e)
            {
                Debug.LogError(e.Message);
            }
        }

        private void OnDestroy()
        {
            voice?.Dispose();
            voice = null;
        }
    }
}
#endif

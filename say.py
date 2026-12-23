"""Quick Piper test: speak some text, or save it as a WAV file.

    python say.py "Hello, this is my local voice."
    python say.py "Hello" --out temp/hello.wav
"""

import argparse

from audio.exceptions import AudioError
from audio.player import play
from tts.exceptions import TTSError
from tts.piper_tts import PiperTTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Speak text with Piper.")
    parser.add_argument("text")
    parser.add_argument("--out", help="save to this WAV file instead of playing")
    parser.add_argument("--speed", type=float, default=None,
                        help="length scale: 0.8 = faster, 1.2 = slower")
    args = parser.parse_args()

    tts = PiperTTS() if args.speed is None else PiperTTS(length_scale=args.speed)
    try:
        tts.load()
        if args.out:
            print(f"Saved to {tts.save(args.text, args.out)}")
        else:
            audio, rate = tts.synthesize(args.text)
            play(audio, rate)
        seconds = len(audio) / rate if not args.out and rate else 0
        print(f"Voice loaded in {tts.load_seconds:.2f}s, speech made in {tts.last_synth_seconds:.2f}s"
              + (f" for {seconds:.1f}s of audio (RTF {tts.last_synth_seconds / seconds:.2f})" if seconds else ""))
    except (TTSError, AudioError) as exc:
        print(f"Error: {exc}")


if __name__ == "__main__":
    main()

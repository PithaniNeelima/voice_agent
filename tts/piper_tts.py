"""Text-to-speech with Piper.

Piper is a small, fast neural TTS that runs offline. A "voice" is two files:
    voices/en_US-lessac-medium.onnx        (the model)
    voices/en_US-lessac-medium.onnx.json   (its settings, like the sample rate)

Download a voice with:
    python -m piper.download_voices en_US-lessac-medium --download-dir voices
"""

import time
from pathlib import Path

import numpy as np

import config
from audio.wav_io import save_wav
from tts.exceptions import TTSError
from tts.text_cleaner import clean_for_speech


class PiperTTS:
    def __init__(self, voice: str = config.PIPER_VOICE, voices_dir: Path = config.VOICES_DIR,
                 length_scale: float = config.PIPER_LENGTH_SCALE, volume: float = config.PIPER_VOLUME,
                 use_cuda: bool = config.PIPER_USE_CUDA, voice_obj=None):
        self.voice_name = voice
        self.voices_dir = Path(voices_dir)
        self.length_scale = length_scale
        self.volume = volume
        self.use_cuda = use_cuda
        self.load_seconds = 0.0
        self.last_synth_seconds = 0.0
        self._voice = voice_obj  # tests can pass a fake voice here
        self.sample_rate = voice_obj.config.sample_rate if voice_obj else 0

    @property
    def model_path(self) -> Path:
        return self.voices_dir / f"{self.voice_name}.onnx"

    @property
    def loaded(self) -> bool:
        return self._voice is not None

    def load(self) -> None:
        if self._voice is not None:
            return
        if not self.model_path.exists():
            raise TTSError(
                f"Piper voice not found: {self.model_path}\n"
                f"  Download it with: python -m piper.download_voices {self.voice_name} "
                f"--download-dir {self.voices_dir}")
        if not Path(str(self.model_path) + ".json").exists():
            raise TTSError(f"Voice settings file missing: {self.model_path}.json")
        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise TTSError("piper-tts is not installed. Run: pip install piper-tts") from exc

        start = time.perf_counter()
        try:
            self._voice = PiperVoice.load(self.model_path, use_cuda=self.use_cuda)
        except Exception as exc:  # broken file, wrong onnxruntime, etc.
            raise TTSError(f"Could not load Piper voice: {exc}") from exc
        self.load_seconds = time.perf_counter() - start
        self.sample_rate = self._voice.config.sample_rate

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Text -> (int16 audio, sample_rate). Empty text gives empty audio."""
        self.load()
        text = clean_for_speech(text)
        if not text:
            return np.zeros(0, dtype=np.int16), self.sample_rate

        from piper import SynthesisConfig  # safe: load() already checked piper is installed
        syn_config = SynthesisConfig(length_scale=self.length_scale, volume=self.volume)

        start = time.perf_counter()
        try:
            # Piper splits the text into sentences itself and gives one chunk per sentence.
            chunks = [np.asarray(c.audio_int16_array, dtype=np.int16).ravel()
                      for c in self._voice.synthesize(text, syn_config)]
        except Exception as exc:
            raise TTSError(f"Piper could not speak this text: {exc}") from exc
        self.last_synth_seconds = time.perf_counter() - start

        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        return audio, self.sample_rate

    def save(self, text: str, path: str | Path) -> Path:
        audio, sample_rate = self.synthesize(text)
        return save_wav(audio, path, sample_rate)

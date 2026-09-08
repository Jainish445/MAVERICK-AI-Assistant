# ─────────────────────────────────────────────
#  voice.py  –  Speech-to-text (faster-whisper) + Text-to-speech (pyttsx3)
# ─────────────────────────────────────────────

import threading
import numpy as np
import sounddevice as sd
import pyttsx3
from faster_whisper import WhisperModel

from config import (
    SAMPLE_RATE,
    WHISPER_MODEL_SIZE,
    SILENCE_THRESHOLD,
    MIN_SILENCE_DURATION,
    MAX_RECORD_DURATION,
    AGENT_NAME,
)


class VoiceInterface:
    def __init__(self):
        print(f"  Loading Whisper '{WHISPER_MODEL_SIZE}' model (CPU)…")
        self._whisper = WhisperModel(
            WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
        )
        print("  Whisper ready.")

        print("  Initialising TTS…")
        self._tts_lock = threading.Lock()
        self._tts = pyttsx3.init()
        self._configure_tts()
        print("  TTS ready.")

    # ── TTS ─────────────────────────────────────────────────────────────────

    def _configure_tts(self):
        voices = self._tts.getProperty("voices")
        if voices:
            # Index 0 → David (male) on most Windows installs
            # Index 1 → Zira (female) – change if preferred
            self._tts.setProperty("voice", voices[0].id)
        self._tts.setProperty("rate", 170)   # words per minute
        self._tts.setProperty("volume", 1.0)

    def speak(self, text: str):
        """Speak aloud and print to console simultaneously."""
        print(f"\n{AGENT_NAME}: {text}")
        with self._tts_lock:
            self._tts.say(text)
            self._tts.runAndWait()

    # ── STT ─────────────────────────────────────────────────────────────────

    def listen(self) -> str:
        """
        Record audio from the microphone.
        Recording stops automatically after MIN_SILENCE_DURATION seconds of
        quiet, or after MAX_RECORD_DURATION seconds total.
        Returns the transcribed string (empty if nothing was heard).
        """
        chunk_ms       = 0.1                                    # 100 ms per chunk
        chunk_samples  = int(SAMPLE_RATE * chunk_ms)
        max_chunks     = int(MAX_RECORD_DURATION / chunk_ms)
        silence_needed = int(MIN_SILENCE_DURATION / chunk_ms)   # consecutive quiet chunks

        audio_chunks    = []
        silent_count    = 0
        speech_started  = False

        print("  Listening…", end="", flush=True)

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
            ) as stream:
                for _ in range(max_chunks):
                    data, _ = stream.read(chunk_samples)
                    audio_chunks.append(data.copy())

                    rms = int(np.abs(data).mean())

                    if rms > SILENCE_THRESHOLD:
                        speech_started = True
                        silent_count   = 0
                        print("▪", end="", flush=True)
                    elif speech_started:
                        silent_count += 1
                        if silent_count >= silence_needed:
                            break  # enough silence → done

        except Exception as e:
            print(f"\n  Audio error: {e}")
            return ""

        print()  # newline after the ▪ dots

        if not speech_started:
            return ""

        # int16 → float32 normalised to [-1, 1] (Whisper requirement)
        audio = np.concatenate(audio_chunks).flatten().astype(np.float32) / 32768.0
        return self._transcribe(audio)

    def _transcribe(self, audio: np.ndarray) -> str:
        try:
            segments, _ = self._whisper.transcribe(
                audio,
                beam_size=3,
                language="en",
                vad_filter=False,   # we already do our own silence detection
            )
            return " ".join(seg.text.strip() for seg in segments).strip()
        except Exception as e:
            print(f"  Transcription error: {e}")
            return ""

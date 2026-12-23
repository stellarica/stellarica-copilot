"""transcribe_file with a stand-in for whisper, and the whisper client's timestamp parsing."""

from __future__ import annotations

import math
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stellarica_copilot import AudioValidationError, TranscriptionCancelled, WhisperServerManager, transcribe_file  # noqa: E402


class FakeWhisper:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe_segments(self, wav: bytes, language: str | None = None):
        self.calls += 1
        return [(0.0, 1.0, f"part {self.calls}"), (1.0, 999.0, "[Music]")], "english"


def recording(path: Path) -> Path:
    """2 s of tone, 2 s of silence, 2 s of tone."""
    tone = b"".join(struct.pack("<h", int(8000 * math.sin(i / 6))) for i in range(32000))
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(tone + bytes(64000) + tone)
    return path


class TranscribeFileTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_offsets_progress_and_hallucination_filter(self) -> None:
        source = self.dir / "a.ogg"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(recording(self.dir / "a.wav")), "-c:a", "libopus", str(source)],
                       check=True, timeout=30)
        progress = []
        result = transcribe_file(source, FakeWhisper(), max_chunk_sec=3, on_progress=lambda *a: progress.append(a))
        self.assertEqual([s.text for s in result.segments], ["part 1", "part 2"])
        self.assertLess(result.segments[0].start, 0.5)
        self.assertAlmostEqual(result.segments[1].start, 4, delta=0.3)
        self.assertEqual(result.language, "english")
        self.assertAlmostEqual(result.duration_sec, 6, delta=0.1)
        self.assertEqual(progress[0][0], 0.0)
        self.assertEqual([len(p[2]) for p in progress], [0, 1, 1])
        self.assertTrue(source.exists(), "the caller owns the source file")

    def test_cancel_and_bad_file(self) -> None:
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(TranscriptionCancelled):
            transcribe_file(recording(self.dir / "a.wav"), FakeWhisper(), cancel=cancel)
        bad = self.dir / "bad.mp3"
        bad.write_bytes(b"not audio" * 100)
        with self.assertRaises(AudioValidationError):
            transcribe_file(bad, FakeWhisper())

    def test_segments_are_read_from_verbose_json(self) -> None:
        client = WhisperServerManager(external_url="http://127.0.0.1:9")
        client._infer = lambda *a: {"language": "auto", "detected_language": "spanish",
                                    "segments": [{"start": 1, "end": 2.5, "text": " hola\n mundo"}]}
        self.assertEqual(client.transcribe_segments(b""), ([(1.0, 2.5, "hola mundo")], "spanish"))


if __name__ == "__main__":
    unittest.main()

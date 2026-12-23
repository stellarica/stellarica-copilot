"""Unit, daemon, and live smoke tests for Phase 6 batch audio upload & chunked analysis."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

COPILOT_ROOT = Path(__file__).resolve().parents[1]

# These suites exercise agy-only behaviour; never reach the real `claude` fallback CLI on the host.
# The fallback itself is covered by tests/test_llm_fallback.py with a mock claude.
os.environ["COPILOT_LLM_FALLBACK"] = "none"
if str(COPILOT_ROOT) not in sys.path:
    sys.path.insert(0, str(COPILOT_ROOT))

from stellarica_copilot.media import probe_audio_file
from stellarica_copilot.batch_audio import (
    MAX_CHUNK_SECONDS,
    AudioValidationError,
    BatchAudioJob,
    execute_batch_audio_job,
    format_hms,
    plan_silence_aware_chunks,
)
from stellarica_copilot.config import DEFAULT_AGY_BIN, DEFAULT_WHISPER_MODEL
from stellarica_copilot.daemon import CopilotDaemonRunner
from stellarica_copilot.llm_agy import AgyClient
from stellarica_copilot.profiles import BUILTIN_BY_ID
from stellarica_copilot.whisper_client import WhisperServerManager

from test_copilot_daemon import _MockWhisperServer, _http_req


def _ffmpeg_generate_tone_segments(
    out_path: Path,
    *,
    codec_args: list[str],
    segments: list[tuple[float, float]] | None = None,
) -> Path:
    """
    Generate a real audio file via /usr/bin/ffmpeg containing alternating tone and silence segments.
    segments: list of (tone_sec, trailing_silence_sec) pairs.
    """
    segs = segments or [(1.2, 0.0)]
    filter_inputs: list[str] = []
    input_args: list[str] = []
    idx = 0
    for tone_sec, sil_sec in segs:
        if tone_sec > 0:
            freq = 440 + (idx * 55)
            input_args.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=frequency={freq}:sample_rate=22050:duration={tone_sec}",
                ]
            )
            filter_inputs.append(f"[{idx}:a]")
            idx += 1
        if sil_sec > 0:
            input_args.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    f"anullsrc=r=22050:cl=mono:d={sil_sec}",
                ]
            )
            filter_inputs.append(f"[{idx}:a]")
            idx += 1

    concat_filter = f"{''.join(filter_inputs)}concat=n={idx}:v=0:a=1[outa]"
    cmd = [
        "/usr/bin/ffmpeg",
        "-y",
        "-v",
        "error",
        *input_args,
        "-filter_complex",
        concat_filter,
        "-map",
        "[outa]",
        *codec_args,
        str(out_path),
    ]
    subprocess.run(cmd, check=True, timeout=20)
    return out_path


def _write_recording_mock_agy(directory: Path, *, mode: str = "ok", delay_s: float = 0.0) -> tuple[Path, Path]:
    log_path = directory / "agy_invocations.jsonl"
    script = directory / f"mock-agy-batch-{mode}"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys, time\n"
        f"delay = {delay_s!r}\n"
        "if delay > 0:\n"
        "    time.sleep(delay)\n"
        "args = sys.argv[1:]\n"
        "model = args[args.index('--model') + 1] if '--model' in args else ''\n"
        "prompt = args[args.index('-p') + 1] if '-p' in args else ''\n"
        f"log_file = pathlib.Path({str(log_path)!r})\n"
        "with log_file.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({'model': model, 'has_schema': '--json-schema' in args, 'prompt': prompt}) + '\\n')\n"
        f"if {mode!r} == 'fail':\n"
        "    sys.stderr.write('simulated agy upstream failure\\n')\n"
        "    sys.exit(1)\n"
        "if '--json-schema' in args:\n"
        "    payload = {\n"
        "        'notes': '- Archmage Solen decoded the Astral Seal at the Obsidian Gate.',\n"
        "        'rollingSummary': 'Cumulative summary: Solen reached the Obsidian Gate and decoded the Astral Seal.',\n"
        "        'cues': [{'category': 'lore', 'title': 'Seal Lore', 'text': 'Cross-check Lady Elara notes.'}],\n"
        "        'entities': [{'name': 'Obsidian Gate', 'type': 'Location', 'aliases': ['Black Gate'], 'summary': 'Ancient portal.'}],\n"
        "    }\n"
        "    print(json.dumps({'conversation_id': 'conv_batch_1', 'usage': {'output_tokens': 32}, 'structured_output': payload}))\n"
        "else:\n"
        "    print(json.dumps({'conversation_id': 'conv_batch_1', 'usage': {'output_tokens': 40}, 'response': '## Session Recap\\n- Archmage Solen opened the Obsidian Gate.'}))\n",
        encoding="utf-8",
    )
    os.chmod(script, 0o755)
    return script, log_path


def _list_copilot_batch_temp_dirs() -> set[str]:
    tmp_root = Path(tempfile.gettempdir())
    return {p.name for p in tmp_root.glob("stellarica-copilot-batch-*")}


def _can_run_live_agy() -> bool:
    if not DEFAULT_AGY_BIN.is_file() or not os.access(DEFAULT_AGY_BIN, os.X_OK):
        return False
    cli_dir = Path.home() / ".gemini" / "antigravity-cli"
    probe_target = cli_dir if cli_dir.exists() else Path.home() / ".gemini"
    return os.access(probe_target, os.W_OK)


class BatchAudioPipelineTests(unittest.TestCase):
    def test_ffprobe_accepts_all_8_audio_formats_and_rejects_non_audio_or_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            formats: list[tuple[str, list[str]]] = [
                ("sample.mp3", ["-c:a", "libmp3lame", "-b:a", "64k"]),
                ("sample.wav", ["-c:a", "pcm_s16le"]),
                ("sample.m4a", ["-c:a", "aac", "-b:a", "64k"]),
                ("sample.aac", ["-c:a", "aac", "-b:a", "64k", "-f", "adts"]),
                ("sample.ogg", ["-c:a", "libvorbis", "-q:a", "2"]),
                ("sample.opus", ["-c:a", "libopus", "-b:a", "48k"]),
                ("sample.flac", ["-c:a", "flac"]),
                ("sample.webm", ["-c:a", "libopus", "-b:a", "48k", "-f", "webm"]),
            ]
            for filename, codec_args in formats:
                fpath = _ffmpeg_generate_tone_segments(d / filename, codec_args=codec_args)
                info = probe_audio_file(fpath)
                self.assertGreater(info.sample_rate, 0, f"Failed sample_rate for {filename}")
                self.assertGreater(info.channels, 0, f"Failed channels for {filename}")

            # 1. Plain text disguised as .mp3 -> 400
            bad_txt = d / "fake.mp3"
            bad_txt.write_text("This is definitely not an MP3 audio stream.\n", encoding="utf-8")
            with self.assertRaises(AudioValidationError) as ctx1:
                probe_audio_file(bad_txt)
            self.assertEqual(ctx1.exception.status_code, 400)

            # 2. Empty file -> 400
            empty_wav = d / "empty.wav"
            empty_wav.write_bytes(b"")
            with self.assertRaises(AudioValidationError) as ctx2:
                probe_audio_file(empty_wav)
            self.assertEqual(ctx2.exception.status_code, 400)

            # 3. Corrupted / truncated WAV header with 0 valid samples -> 400
            corrupt_wav = d / "corrupt.wav"
            corrupt_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00")
            with self.assertRaises(AudioValidationError) as ctx3:
                probe_audio_file(corrupt_wav)
            self.assertEqual(ctx3.exception.status_code, 400)

            # 4. Video container with real video stream -> 400
            video_webm = d / "video.webm"
            subprocess.run(
                [
                    "/usr/bin/ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=64x64:d=0.5",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=0.5",
                    "-c:v",
                    "libvpx",
                    "-c:a",
                    "libopus",
                    str(video_webm),
                ],
                check=True,
                timeout=20,
            )
            with self.assertRaises(AudioValidationError) as ctx4:
                probe_audio_file(video_webm)
            self.assertEqual(ctx4.exception.status_code, 400)

    def test_multi_chunk_silence_splitting_hms_offsets_rolling_summary_and_temp_cleanup(self) -> None:
        self.assertEqual(format_hms(0.0), "00:00:00")
        self.assertEqual(format_hms(89.9), "00:01:29")
        self.assertEqual(format_hms(3661.2), "01:01:01")

        before_temp_dirs = _list_copilot_batch_temp_dirs()
        with tempfile.TemporaryDirectory() as tmp, _MockWhisperServer() as whisper:
            d = Path(tmp)
            # 7 tone segments (1.8s tone + 0.9s silence) -> splits into 7 chunks at max_chunk_sec=2.5,
            # triggering 2 LLM analysis batches (6 + 1) so rollingSummary is passed to batch #2!
            ogg_path = _ffmpeg_generate_tone_segments(
                d / "long_recording.ogg",
                codec_args=["-c:a", "libvorbis", "-q:a", "2"],
                segments=[(1.8, 0.9)] * 6 + [(1.8, 0.0)],
            )
            whisper.state["queue"] = [
                f"Segment {i} spoken at the Obsidian Gate." for i in range(1, 10)
            ]
            agy_script, agy_log = _write_recording_mock_agy(d, mode="ok")
            profile = dict(BUILTIN_BY_ID["ttrpg-session"])

            whisper_mgr = WhisperServerManager(external_url=whisper.url)
            agy_client = AgyClient(
                agy_bin=str(agy_script),
                model=profile["defaultModel"],
                recap_model=profile["recapModel"],
            )

            # Verify max_chunk_sec > 90 is strictly clamped to 90s
            wav_check = _ffmpeg_generate_tone_segments(
                d / "clamp_check.wav",
                codec_args=["-c:a", "pcm_s16le"],
                segments=[(1.0, 0.0)],
            )
            subprocess.run(
                [
                    "/usr/bin/ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(wav_check),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(d / "clamp_16k.wav"),
                ],
                check=True,
            )
            _, clamped_spans = plan_silence_aware_chunks(d / "clamp_16k.wav", max_chunk_sec=999.0)
            self.assertEqual(len(clamped_spans), 1)
            self.assertLessEqual(clamped_spans[0].duration_sec, MAX_CHUNK_SECONDS)

            progress_events: list[dict[str, Any]] = []
            transcript_events: list[dict[str, Any]] = []
            analysis_batches: list[dict[str, Any]] = []
            recaps: list[str] = []
            errors: list[dict[str, Any]] = []
            notes_acc: list[str] = []

            def on_analysis(a: dict[str, Any]) -> list[str]:
                analysis_batches.append(a)
                for ln in str(a.get("notes") or "").splitlines():
                    if ln.strip() and ln not in notes_acc:
                        notes_acc.append(ln)
                return list(notes_acc)

            job = BatchAudioJob(job_id="job_unit_1", session_id="sess_unit_1", filename="long_recording.ogg")
            execute_batch_audio_job(
                job=job,
                source_path=ogg_path,
                whisper_client=whisper_mgr,
                agy_client=agy_client,
                profile=profile,
                language="en",
                context_text="Vault Context: Lady Elara holds the Silver Key.",
                max_chunk_sec=2.5,
                delete_source=True,
                on_progress=progress_events.append,
                on_transcript=transcript_events.append,
                on_analysis=on_analysis,
                on_recap=recaps.append,
                on_error=errors.append,
            )

            self.assertEqual(errors, [])
            self.assertEqual(job.status, "done")
            self.assertEqual(job.stage, "done")
            self.assertEqual(job.percent, 100)
            self.assertFalse(ogg_path.exists(), "delete_source=True must delete uploaded input file")

            # Verify stage sequence decoding -> transcribing -> analyzing -> recapping -> done
            seen_stages: list[str] = []
            for p in progress_events:
                st = p["stage"]
                if not seen_stages or seen_stages[-1] != st:
                    seen_stages.append(st)
            self.assertEqual(
                seen_stages,
                ["decoding", "transcribing", "analyzing", "recapping", "done"],
            )

            # Verify multi-chunk sequential transcription with [HH:MM:SS] offsets and bounded <=2.5s duration
            self.assertGreaterEqual(len(transcript_events), 6)
            prev_offset = -1.0
            for idx, ev in enumerate(transcript_events, start=1):
                self.assertLessEqual(ev["durationSec"], 2.51)
                self.assertGreater(ev["offsetSec"], prev_offset)
                prev_offset = ev["offsetSec"]
                self.assertRegex(ev["text"], r"^\[\d{2}:\d{2}:\d{2}\] Segment \d+ spoken")
                self.assertEqual(ev["chunkIndex"], idx)
            self.assertTrue(transcript_events[0]["text"].startswith("[00:00:00]"))
            self.assertGreaterEqual(transcript_events[1]["offsetSec"], 2.0)

            # Verify 2 analysis batches + 1 recap call; batch #2 received ROLLING SUMMARY SO FAR; recap used recapModel
            invocations = [
                json.loads(line)
                for line in agy_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            schema_calls = [c for c in invocations if c["has_schema"]]
            recap_calls = [c for c in invocations if not c["has_schema"]]
            self.assertGreaterEqual(len(schema_calls), 2)
            self.assertIn("Vault Context: Lady Elara", schema_calls[0]["prompt"])
            self.assertIn("ROLLING SUMMARY SO FAR", schema_calls[1]["prompt"])
            self.assertEqual(len(recap_calls), 1)
            self.assertEqual(recap_calls[0]["model"], profile["recapModel"])
            self.assertEqual(len(recaps), 1)
            self.assertIn("Session Recap", recaps[0])

        after_temp_dirs = _list_copilot_batch_temp_dirs()
        self.assertEqual(after_temp_dirs - before_temp_dirs, set())

    def test_daemon_batch_audio_sse_cancel_and_error_cleanup_without_synthetic_fallbacks(self) -> None:
        before_temp_dirs = _list_copilot_batch_temp_dirs()
        with tempfile.TemporaryDirectory() as tmp, _MockWhisperServer() as whisper:
            d = Path(tmp)
            tok_path = d / "token"
            agy_ok, _ = _write_recording_mock_agy(d, mode="ok")
            os.environ["COPILOT_AGY_BIN"] = str(agy_ok)

            runner = CopilotDaemonRunner(
                host="127.0.0.1",
                port=0,
                token_path=tok_path,
                whisper_url=whisper.url,
            ).start_background()
            try:
                base = runner.base_url
                tok = runner.token

                code, sess = _http_req(
                    f"{base}/sessions",
                    method="POST",
                    token=tok,
                    json_body={"profileId": "ttrpg-session", "audioSource": "file_upload"},
                )
                self.assertEqual(code, 201)
                sid = sess["sessionId"]

                # 1. Invalid non-audio binary stream -> 400 & zero leftover temp files
                code, bad_res = _http_req(
                    f"{base}/sessions/{sid}/batch-audio?filename=bad.mp3",
                    method="POST",
                    token=tok,
                    raw_body=b"NOT_AN_AUDIO_FILE_AT_ALL",
                    content_type="audio/mpeg",
                )
                self.assertEqual(code, 400)
                self.assertIn("error", bad_res)

                # 2. Valid MP3 binary stream -> 202 + SSE progress -> done
                mp3_path = _ffmpeg_generate_tone_segments(
                    d / "daemon_valid.mp3",
                    codec_args=["-c:a", "libmp3lame", "-b:a", "64k"],
                    segments=[(1.2, 0.8), (1.2, 0.0)],
                )
                whisper.state["queue"] = ["First hall.", "Second chamber."]
                code, job_res = _http_req(
                    f"{base}/sessions/{sid}/batch-audio?filename=daemon_valid.mp3&maxChunkSec=1.8",
                    method="POST",
                    token=tok,
                    raw_body=mp3_path.read_bytes(),
                    content_type="audio/mpeg",
                )
                self.assertEqual(code, 202)
                jid = job_res["jobId"]

                deadline = time.monotonic() + 15.0
                final_job: dict[str, Any] = {}
                while time.monotonic() < deadline:
                    c, j_data = _http_req(f"{base}/sessions/{sid}/jobs/{jid}", token=tok)
                    self.assertEqual(c, 200)
                    assert isinstance(j_data, dict)
                    final_job = j_data
                    if final_job.get("status") in ("done", "failed", "cancelled"):
                        break
                    time.sleep(0.05)
                self.assertEqual(final_job.get("status"), "done")
                self.assertEqual(final_job.get("stage"), "done")
                self.assertEqual(final_job.get("percent"), 100)

                # 3. Cancel mid-flight when Whisper is slow -> status cancelled + source deleted
                whisper.state["delay"] = 0.6
                cancel_wav = _ffmpeg_generate_tone_segments(
                    Path(tempfile.gettempdir()) / f"copilot-cancel-test-{os.getpid()}.wav",
                    codec_args=["-c:a", "pcm_s16le"],
                    segments=[(1.2, 0.8), (1.2, 0.8), (1.2, 0.0)],
                )
                code, c_job_res = _http_req(
                    f"{base}/sessions/{sid}/batch-audio",
                    method="POST",
                    token=tok,
                    json_body={
                        "filePath": str(cancel_wav),
                        "filename": "cancel.wav",
                        "deleteSource": True,
                        "maxChunkSec": 1.6,
                    },
                )
                self.assertEqual(code, 202)
                cancel_jid = c_job_res["jobId"]
                time.sleep(0.15)
                c_code, c_body = _http_req(
                    f"{base}/sessions/{sid}/jobs/{cancel_jid}/cancel",
                    method="POST",
                    token=tok,
                )
                whisper.state["delay"] = 0.0
                self.assertEqual(c_code, 200)
                self.assertTrue(c_body["cancelled"])
                self.assertFalse(cancel_wav.exists(), "Cancelled job must delete source temp file")

                # 4. Whisper 503 error -> job fails transparently with zero fabricated transcript
                code, err_sess = _http_req(
                    f"{base}/sessions",
                    method="POST",
                    token=tok,
                    json_body={"profileId": "general-notes", "audioSource": "file_upload"},
                )
                err_sid = err_sess["sessionId"]
                whisper.state["force_status"] = 503
                fail_wav = _ffmpeg_generate_tone_segments(
                    Path(tempfile.gettempdir()) / f"copilot-fail-test-{os.getpid()}.wav",
                    codec_args=["-c:a", "pcm_s16le"],
                    segments=[(1.0, 0.0)],
                )
                code, f_job_res = _http_req(
                    f"{base}/sessions/{err_sid}/batch-audio",
                    method="POST",
                    token=tok,
                    json_body={
                        "filePath": str(fail_wav),
                        "filename": "fail.wav",
                        "deleteSource": True,
                    },
                )
                self.assertEqual(code, 202)
                fail_jid = f_job_res["jobId"]
                deadline = time.monotonic() + 10.0
                f_state: dict[str, Any] = {}
                while time.monotonic() < deadline:
                    _, j_data = _http_req(f"{base}/sessions/{err_sid}/jobs/{fail_jid}", token=tok)
                    assert isinstance(j_data, dict)
                    f_state = j_data
                    if f_state.get("status") != "running":
                        break
                    time.sleep(0.05)
                whisper.state["force_status"] = None
                self.assertEqual(f_state.get("status"), "failed")
                self.assertFalse(fail_wav.exists(), "Failed job must delete source temp file")
                with runner.state.lock:
                    self.assertEqual(runner.state.sessions[err_sid].transcripts, [])
                    self.assertEqual(runner.state.sessions[err_sid].notes, [])
            finally:
                os.environ.pop("COPILOT_AGY_BIN", None)
                runner.stop()

        after_temp_dirs = _list_copilot_batch_temp_dirs()
        self.assertEqual(after_temp_dirs - before_temp_dirs, set())

    def test_live_gpu_whisper_server_and_agy_smoke(self) -> None:
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if not espeak or not shutil.which("whisper-server") or not DEFAULT_WHISPER_MODEL.is_file():
            self.skipTest("Local whisper-server, model, or espeak-ng unavailable")
        if not _can_run_live_agy():
            self.skipTest("agy CLI state directory is read-only in current sandbox")

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            raw_wav = d / "speech.wav"
            mp3_path = d / "speech.mp3"
            subprocess.run(
                [
                    espeak,
                    "-s",
                    "145",
                    "-w",
                    str(raw_wav),
                    "Archmage Solen met Lady Elara at the Obsidian Gate to inspect the Brass Astrolabe.",
                ],
                check=True,
                timeout=15,
            )
            subprocess.run(
                [
                    "/usr/bin/ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(raw_wav),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "96k",
                    str(mp3_path),
                ],
                check=True,
                timeout=15,
            )

            whisper_mgr = WhisperServerManager(model_path=DEFAULT_WHISPER_MODEL, language="en")
            profile = dict(BUILTIN_BY_ID["ttrpg-session"])
            agy_client = AgyClient(
                agy_bin=str(DEFAULT_AGY_BIN),
                model=profile["defaultModel"],
                recap_model=profile["recapModel"],
            )
            transcripts: list[str] = []
            notes_acc: list[str] = []
            recaps: list[str] = []
            errors: list[dict[str, Any]] = []

            def on_analysis(a: dict[str, Any]) -> list[str]:
                for ln in str(a.get("notes") or "").splitlines():
                    if ln.strip():
                        notes_acc.append(ln)
                return list(notes_acc)

            job = BatchAudioJob(job_id="job_live_1", session_id="sess_live_1", filename="speech.mp3")
            try:
                execute_batch_audio_job(
                    job=job,
                    source_path=mp3_path,
                    whisper_client=whisper_mgr,
                    agy_client=agy_client,
                    profile=profile,
                    language="en",
                    context_text="Lady Elara is guardian of the Obsidian Gate.",
                    delete_source=True,
                    on_progress=lambda _: None,
                    on_transcript=lambda t: transcripts.append(str(t["text"])),
                    on_analysis=on_analysis,
                    on_recap=recaps.append,
                    on_error=errors.append,
                )
            finally:
                whisper_mgr.stop()

            self.assertEqual(errors, [])
            self.assertEqual(job.status, "done")
            self.assertFalse(mp3_path.exists())
            self.assertGreaterEqual(len(transcripts), 1)
            self.assertRegex(transcripts[0], r"^\[\d{2}:\d{2}:\d{2}\]")
            self.assertTrue(any("gate" in t.lower() or "astrolabe" in t.lower() for t in transcripts))
            self.assertGreaterEqual(len(notes_acc), 1)
            self.assertEqual(len(recaps), 1)
            self.assertGreater(len(recaps[0].strip()), 20)


if __name__ == "__main__":
    unittest.main()

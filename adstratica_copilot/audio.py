"""In-memory audio processing, energy VAD, PipeWire dual-stream capture, and MP3 mixing."""

from __future__ import annotations

import array
import base64
import collections
import io
import json
import math
import queue
import shutil
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any

from .config import (
    CHANNELS,
    FRAME_BYTES,
    QUEUE_MAXSIZE,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    is_hallucination,
)

ANSI_RESET = "\033[0m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_RED = "\033[31m"


def rms_s16le(frame: bytes) -> float:
    """Compute RMS amplitude for a 16-bit signed little-endian PCM frame."""
    if not frame:
        return 0.0
    if len(frame) % 2 != 0:
        raise ValueError("PCM s16le frame byte length must be even.")
    samples = array.array("h")
    samples.frombytes(frame)
    if not samples:
        return 0.0
    total = 0
    for s in samples:
        total += s * s
    return math.sqrt(total / len(samples))


def pcm_to_wav_bytes(pcm: bytes) -> bytes:
    """Wrap raw 16 kHz mono s16le PCM bytes in an in-memory WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm_bytes(raw: bytes) -> bytes:
    """Extract raw PCM frames from an in-memory WAV container."""
    with wave.open(io.BytesIO(raw), "rb") as wf:
        return wf.readframes(wf.getnframes())


def extract_pcm_payload(raw: bytes, content_type: str = "") -> bytes:
    """Extract raw s16le PCM bytes from octet-stream, WAV, or JSON base64 payload."""
    ct = (content_type or "").lower()
    if "application/json" in ct:
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("JSON audio payload must be an object.")
        b64 = obj.get("pcmBase64") or obj.get("audioBase64") or ""
        if not isinstance(b64, str) or not b64:
            return b""
        raw = base64.b64decode(b64, validate=True)
    if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return wav_to_pcm_bytes(raw)
    if len(raw) % 2 != 0:
        raise ValueError("Raw s16le PCM byte length must be even.")
    return raw


def get_pw_dump() -> list[dict[str, Any]]:
    try:
        res = subprocess.run(
            ["pw-dump"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except FileNotFoundError:
        return []
    if res.returncode != 0 or not res.stdout.strip():
        return []
    try:
        data = json.loads(res.stdout)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def list_audio_apps() -> list[dict[str, Any]]:
    """Return active PipeWire Stream/Output/Audio nodes."""
    objs = get_pw_dump()
    apps: list[dict[str, Any]] = []
    for obj in objs:
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        info = obj.get("info") or {}
        props = info.get("props") or {}
        if props.get("media.class") != "Stream/Output/Audio":
            continue
        apps.append(
            {
                "id": obj.get("id"),
                "state": info.get("state", "unknown"),
                "application.name": props.get("application.name", ""),
                "node.name": props.get("node.name", ""),
                "media.name": props.get("media.name", ""),
            }
        )
    return apps


class PipeWireLinker(threading.Thread):
    """Watches PipeWire graph and links Discord/app audio streams to our capture node."""

    def __init__(
        self,
        patterns: list[str],
        capture_node_name: str,
        printer: Any,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(daemon=True)
        self.patterns = [p.strip().lower() for p in patterns if p.strip()]
        self.capture_node_name = capture_node_name
        self.printer = printer
        self.stop_event = stop_event
        self._last_connected_ids: set[int] = set()
        self._warned_waiting = False

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._sync_links()
            except Exception as exc:
                self.printer.print_line(
                    f"{ANSI_YELLOW}[PipeWire] Link watcher error: {exc}{ANSI_RESET}"
                )
            self.stop_event.wait(2.0)

    def _sync_links(self) -> None:
        objs = get_pw_dump()
        if not objs:
            return

        target_node_id: int | None = None
        matching_streams: dict[int, str] = {}
        node_out_ports: dict[int, list[int]] = collections.defaultdict(list)
        node_in_ports: dict[int, list[int]] = collections.defaultdict(list)
        existing_links: set[tuple[int, int]] = set()

        for obj in objs:
            otype = obj.get("type")
            info = obj.get("info") or {}
            props = info.get("props") or {}

            if otype == "PipeWire:Interface:Node":
                nname = str(props.get("node.name", ""))
                if nname == self.capture_node_name:
                    target_node_id = obj.get("id")
                    continue
                if props.get("media.class") == "Stream/Output/Audio":
                    haystack = " ".join(
                        [
                            str(props.get("application.name", "")),
                            nname,
                            str(props.get("media.name", "")),
                        ]
                    ).lower()
                    if any(pat in haystack for pat in self.patterns):
                        label = (
                            props.get("application.name")
                            or nname
                            or f"node-{obj.get('id')}"
                        )
                        matching_streams[int(obj["id"])] = str(label)

            elif otype == "PipeWire:Interface:Port":
                node_id = props.get("node.id")
                if node_id is None:
                    continue
                direction = info.get("direction")
                port_id = int(obj["id"])
                if direction == "output":
                    node_out_ports[int(node_id)].append(port_id)
                elif direction == "input":
                    node_in_ports[int(node_id)].append(port_id)

            elif otype == "PipeWire:Interface:Link":
                out_p = info.get("output-port-id")
                in_p = info.get("input-port-id")
                if out_p is not None and in_p is not None:
                    existing_links.add((int(out_p), int(in_p)))

        if target_node_id is None:
            return

        in_ports = node_in_ports.get(target_node_id, [])
        if not in_ports:
            return

        if not matching_streams:
            if self._last_connected_ids:
                self.printer.print_line(
                    f"{ANSI_YELLOW}[PipeWire] Discord audio stream ended; waiting for reconnect...{ANSI_RESET}"
                )
                self._last_connected_ids.clear()
                self._warned_waiting = True
            elif not self._warned_waiting:
                self.printer.print_line(
                    f"{ANSI_YELLOW}[PipeWire] Waiting for Discord voice stream (join a voice channel)...{ANSI_RESET}"
                )
                self._warned_waiting = True
            return

        dst_port = in_ports[0]
        newly_connected: list[str] = []
        current_ids = set(matching_streams.keys())

        for stream_id, label in matching_streams.items():
            out_ports = node_out_ports.get(stream_id, [])
            if not out_ports:
                continue
            linked_any = False
            for src_port in out_ports:
                if (src_port, dst_port) in existing_links:
                    linked_any = True
                    continue
                res = subprocess.run(
                    ["pw-link", str(src_port), str(dst_port)],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if res.returncode == 0 or "File exists" in res.stderr:
                    linked_any = True
            if linked_any and stream_id not in self._last_connected_ids:
                newly_connected.append(f"{label} (node {stream_id})")

        if newly_connected:
            self._warned_waiting = False
            self.printer.print_line(
                f"{ANSI_GREEN}[PipeWire] Linked Discord stream: {', '.join(newly_connected)}{ANSI_RESET}"
            )

        self._last_connected_ids = current_ids


class AudioCaptureWorker(threading.Thread):
    """Captures raw 16 kHz mono PCM from pw-record, runs energy VAD, and queues WAV chunks."""

    def __init__(
        self,
        speaker_label: str,
        pw_cmd: list[str],
        vad_threshold: float,
        whisper_client: Any,
        on_transcript: Any,
        printer: Any,
        stop_event: threading.Event,
        wav_record_path: Path | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.speaker_label = speaker_label
        self.pw_cmd = pw_cmd
        self.vad_threshold = vad_threshold
        self.whisper_client = whisper_client
        self.on_transcript = on_transcript
        self.printer = printer
        self.stop_event = stop_event
        self.wav_record_path = wav_record_path
        self.proc: subprocess.Popen[bytes] | None = None
        self._chunk_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=QUEUE_MAXSIZE)

    def run(self) -> None:
        transcriber = threading.Thread(target=self._transcribe_loop, daemon=True)
        transcriber.start()

        wav_file: wave.Wave_write | None = None
        if self.wav_record_path is not None:
            wav_file = wave.open(str(self.wav_record_path), "wb")
            wav_file.setnchannels(CHANNELS)
            wav_file.setsampwidth(SAMPLE_WIDTH)
            wav_file.setframerate(SAMPLE_RATE)

        pre_roll: collections.deque[bytes] = collections.deque(maxlen=3)
        speech_frames: list[bytes] = []
        in_speech = False
        silence_count = 0
        max_speech_frames = 200  # 20s
        min_speech_frames = 6  # 0.6s
        end_silence_frames = 12  # 1.2s

        try:
            self.proc = subprocess.Popen(
                self.pw_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert self.proc.stdout is not None

            while not self.stop_event.is_set():
                frame = self._read_exact(self.proc.stdout, FRAME_BYTES)
                if not frame:
                    break
                if wav_file is not None:
                    wav_file.writeframes(frame)

                energy = rms_s16le(frame)
                if energy >= self.vad_threshold:
                    if not in_speech:
                        in_speech = True
                        speech_frames = list(pre_roll)
                    speech_frames.append(frame)
                    silence_count = 0
                    if len(speech_frames) >= max_speech_frames:
                        self._submit_frames(speech_frames)
                        speech_frames = []
                        in_speech = False
                        silence_count = 0
                else:
                    if in_speech:
                        speech_frames.append(frame)
                        silence_count += 1
                        if silence_count >= end_silence_frames:
                            if len(speech_frames) >= min_speech_frames + end_silence_frames // 2:
                                self._submit_frames(speech_frames)
                            speech_frames = []
                            in_speech = False
                            silence_count = 0
                    else:
                        pre_roll.append(frame)

            if in_speech and len(speech_frames) >= min_speech_frames:
                self._submit_frames(speech_frames)

        except Exception as exc:
            if not self.stop_event.is_set():
                self.printer.print_line(
                    f"{ANSI_RED}[Audio {self.speaker_label}] Error: {exc}{ANSI_RESET}"
                )
        finally:
            self.stop_proc()
            if wav_file is not None:
                wav_file.close()
            try:
                self._chunk_queue.put_nowait(None)
            except queue.Full:
                try:
                    self._chunk_queue.get_nowait()
                    self._chunk_queue.put_nowait(None)
                except queue.Empty:
                    pass
            transcriber.join(timeout=5)

    @staticmethod
    def _read_exact(stream: Any, size: int) -> bytes:
        buf = bytearray()
        while len(buf) < size:
            chunk = stream.read(size - len(buf))
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf)

    def _submit_frames(self, frames: list[bytes]) -> None:
        wav_bytes = pcm_to_wav_bytes(b"".join(frames))
        try:
            self._chunk_queue.put_nowait(wav_bytes)
        except queue.Full:
            self.printer.print_line(
                f"{ANSI_YELLOW}[Whisper] Queue full for {self.speaker_label}; dropping oldest chunk.{ANSI_RESET}"
            )
            try:
                self._chunk_queue.get_nowait()
                self._chunk_queue.put_nowait(wav_bytes)
            except queue.Empty:
                pass

    def _transcribe_loop(self) -> None:
        while True:
            wav_bytes = self._chunk_queue.get()
            if wav_bytes is None:
                break
            try:
                text = self.whisper_client.transcribe_wav(wav_bytes)
                if not is_hallucination(text):
                    self.on_transcript(self.speaker_label, text)
            except Exception as exc:
                if not self.stop_event.is_set():
                    self.printer.print_line(
                        f"{ANSI_YELLOW}[Whisper {self.speaker_label}] Error: {exc}{ANSI_RESET}"
                    )

    def stop_proc(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=1)


def mix_wavs_to_mp3(
    me_wav: Path,
    party_wav: Path,
    out_mp3: Path,
    printer: Any,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        printer.print_line(
            f"{ANSI_YELLOW}[Audio] ffmpeg not found; kept raw WAV files in {out_mp3.parent}{ANSI_RESET}"
        )
        return
    inputs: list[str] = []
    if me_wav.is_file() and me_wav.stat().st_size > 44:
        inputs.append(str(me_wav))
    if party_wav.is_file() and party_wav.stat().st_size > 44:
        inputs.append(str(party_wav))
    if not inputs:
        return

    if len(inputs) == 2:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            inputs[0],
            "-i",
            inputs[1],
            "-filter_complex",
            "amix=inputs=2:duration=longest:dropout_transition=2",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "96k",
            str(out_mp3),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            inputs[0],
            "-c:a",
            "libmp3lame",
            "-b:a",
            "96k",
            str(out_mp3),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0:
        printer.print_line(f"{ANSI_GREEN}[Audio] Saved mixed session MP3: {out_mp3}{ANSI_RESET}")
    else:
        printer.print_line(
            f"{ANSI_YELLOW}[Audio] MP3 mix failed (raw WAVs kept): {res.stderr.strip()}{ANSI_RESET}"
        )

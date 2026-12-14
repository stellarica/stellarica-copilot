"""CLI entrypoint preserving standalone ttrpg-copilot flags/commands + daemon mode."""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import signal
import sys
import threading
from pathlib import Path
from typing import Any

from .audio import (
    ANSI_GREEN,
    ANSI_RED,
    ANSI_RESET,
    ANSI_YELLOW,
    AudioCaptureWorker,
    PipeWireLinker,
    list_audio_apps,
    mix_wavs_to_mp3,
)
from .config import (
    CHANNELS,
    DEFAULT_APP_PATTERNS,
    DEFAULT_CAMPAIGN_DIR,
    DEFAULT_DAEMON_HOST,
    DEFAULT_DAEMON_PORT,
    DEFAULT_MODEL,
    DEFAULT_VAD_THRESHOLD,
    DEFAULT_WHISPER_MODEL,
    DISCORD_NODE_NAME,
    SAMPLE_RATE,
    default_token_path,
    resolve_daemon_host,
    resolve_daemon_port,
    resolve_whisper_url,
)
from .daemon import CopilotDaemonRunner
from .llm_agy import AgyClient, parse_copilot_response, resolve_agy_bin
from .whisper_client import WhisperServerManager, resolve_whisper_server

ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
ANSI_CYAN = "\033[36m"
ANSI_MAGENTA = "\033[35m"


def now_hms() -> str:
    return dt.datetime.now().strftime("%H:%M:%S")


def load_campaign_context(campaign_dir: Path, max_chars: int = 24000) -> str:
    """Load campaign-context.md and any markdown/text files in <campaign_dir>/context/."""
    parts: list[str] = []
    main_ctx = campaign_dir / "campaign-context.md"
    if main_ctx.is_file():
        text = main_ctx.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            parts.append(f"## {main_ctx.name}\n{text}")

    ctx_dir = campaign_dir / "context"
    if ctx_dir.is_dir():
        for path in sorted(ctx_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    rel = path.relative_to(campaign_dir)
                    parts.append(f"## {rel}\n{text}")

    combined = "\n\n".join(parts)
    if len(combined) > max_chars:
        combined = (
            combined[:max_chars]
            + "\n\n[... campaign context truncated for prompt size ...]"
        )
    return combined


class ConsolePrinter:
    """Thread-safe ANSI printer that coordinates with interactive terminal input."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def print_line(self, msg: str) -> None:
        with self._lock:
            sys.stdout.write(f"\r\033[K{msg}\n")
            sys.stdout.flush()

    def print_panel(self, title: str, color: str, body: str) -> None:
        with self._lock:
            sys.stdout.write(
                f"\r\033[K{color}{ANSI_BOLD}=== {title} ({now_hms()}) ==={ANSI_RESET}\n"
            )
            for line in body.rstrip().splitlines():
                sys.stdout.write(f"{line}\n")
            sys.stdout.write(f"{color}{'=' * (len(title) + 19)}{ANSI_RESET}\n")
            sys.stdout.flush()


class GeminiCopilot:
    """Legacy CLI Gemini 4 Hydrogen session controller via /home/prime/.local/bin/agy."""

    def __init__(
        self,
        agy_bin: str,
        model: str,
        campaign_dir: Path,
        session_dir: Path,
        campaign_context: str,
        printer: ConsolePrinter,
        effort: str | None = None,
    ) -> None:
        self.client = AgyClient(agy_bin=agy_bin, model=model, effort=effort, cwd=campaign_dir)
        self.campaign_dir = campaign_dir
        self.session_dir = session_dir
        self.campaign_context = campaign_context
        self.printer = printer

        self.notes_file = session_dir / "live-notes.md"
        self.recs_file = session_dir / "recommendations.md"
        self.notes_file.write_text(
            f"# TTRPG Live Notes ({session_dir.name})\n\n", encoding="utf-8"
        )
        self.recs_file.write_text(
            f"# TTRPG Recommendations ({session_dir.name})\n\n", encoding="utf-8"
        )

    @property
    def turns(self) -> int:
        return self.client.turns

    @property
    def conversation_id(self) -> str | None:
        return self.client.conversation_id

    @property
    def total_tokens(self) -> int:
        return self.client.total_tokens

    def _build_initial_prompt(self, transcript_chunk: str) -> str:
        ctx_block = (
            f"\n\n=== CAMPAIGN CONTEXT ===\n{self.campaign_context}\n=== END CONTEXT ===\n"
            if self.campaign_context
            else ""
        )
        return (
            "You are a concise, high-signal live TTRPG session co-pilot for the player labeled [Me] "
            "(other players and the GM on Discord are labeled [Party]).\n"
            "Do NOT invoke any tools or inspect files; use only the context and transcript provided here.\n"
            "Respond in the same language the players are using.\n"
            "For every transcript batch, respond using EXACTLY these two markdown headings:\n"
            "### Notes\n"
            "- Concise bullet points capturing ONLY new plot developments, NPCs, locations, clues, loot, quests, or promises. Write 'None' if only casual banter.\n"
            "### Recommendations\n"
            "- 1 to 3 brief, actionable suggestions for [Me] (relevant items/abilities, lore callbacks, questions to ask, tactical reminders). Write 'None' if nothing needs flagging.\n"
            f"{ctx_block}\n"
            f"=== TRANSCRIPT BATCH ===\n{transcript_chunk}"
        )

    def send_transcript_batch(self, lines: list[str]) -> None:
        if not lines:
            return
        chunk = "\n".join(lines)
        if self.client.conversation_id is None:
            prompt = self._build_initial_prompt(chunk)
        else:
            prompt = (
                "New live transcript lines arrived. Remember: no tools, stay concise, "
                "and output ONLY '### Notes' and '### Recommendations'.\n\n"
                f"=== TRANSCRIPT BATCH ===\n{chunk}"
            )
        data = self.client.invoke(prompt)
        reply = str(data.get("response", "")).strip()
        notes, recs = parse_copilot_response(reply)
        ts = now_hms()

        if notes and notes.lower() != "none":
            with self.notes_file.open("a", encoding="utf-8") as f:
                f.write(f"## {ts}\n{notes}\n\n")
            self.printer.print_panel("LIVE NOTES", ANSI_CYAN, notes)

        if recs and recs.lower() != "none":
            with self.recs_file.open("a", encoding="utf-8") as f:
                f.write(f"## {ts}\n{recs}\n\n")
            self.printer.print_panel("RECOMMENDATIONS", ANSI_MAGENTA, recs)

    def ask(self, question: str) -> None:
        if self.client.conversation_id is None:
            ctx_block = (
                f"Campaign context:\n{self.campaign_context}\n\n"
                if self.campaign_context
                else ""
            )
            prompt = (
                "You are a concise TTRPG co-pilot for [Me]. Do not invoke tools.\n"
                f"{ctx_block}Player question: {question}"
            )
        else:
            prompt = (
                "Quick mid-session question from [Me] (answer concisely, no tools):\n"
                f"{question}"
            )
        data = self.client.invoke(prompt)
        reply = str(data.get("response", "")).strip()
        self.printer.print_panel("ANSWER", ANSI_GREEN, reply)

    def generate_recap(self) -> Path:
        if self.client.conversation_id is None:
            transcript_path = self.session_dir / "transcript.md"
            transcript = (
                transcript_path.read_text(encoding="utf-8", errors="replace")
                if transcript_path.is_file()
                else ""
            )
            prompt = (
                "Create a structured TTRPG session recap (Summary, Key Events, NPCs & Locations, "
                "Loot/Rewards, Open Threads) from this transcript:\n\n" + transcript
            )
        else:
            prompt = (
                "The session has ended. Write a clean, structured session recap in markdown with sections: "
                "Summary, Key Events, NPCs & Locations, Loot/Items/Changes, and Open Threads / Next Steps."
            )
        data = self.client.invoke(prompt, timeout_s=180.0)
        reply = str(data.get("response", "")).strip()
        recap_file = self.session_dir / "session-recap.md"
        recap_file.write_text(reply + "\n", encoding="utf-8")
        self.printer.print_panel(f"SESSION RECAP -> {recap_file.name}", ANSI_GREEN, reply)
        return recap_file


def run_self_check(args: argparse.Namespace) -> int:
    ok = True
    checks = [
        ("whisper-server", resolve_whisper_server()),
        ("pw-record", shutil.which("pw-record")),
        ("pw-dump", shutil.which("pw-dump")),
        ("pw-link", shutil.which("pw-link")),
        ("agy", resolve_agy_bin()),
        ("ffmpeg (optional for --record-audio)", shutil.which("ffmpeg")),
    ]
    for name, path in checks:
        if path:
            print(f"[OK] {name}: {path}")
        else:
            is_opt = "optional" in name
            tag = "[WARN]" if is_opt else "[MISSING]"
            print(f"{tag} {name}")
            if not is_opt:
                ok = False

    model_path = Path(args.whisper_model)
    if model_path.is_file():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"[OK] whisper model: {model_path} ({size_mb:.1f} MiB)")
    else:
        print(f"[MISSING] whisper model: {model_path}")
        ok = False

    if shutil.which("vulkaninfo"):
        print("[OK] vulkaninfo available")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ttrpg-copilot",
        description="Live TTRPG & Adstratica audio copilot using PipeWire, whisper-cpp (GPU), and Gemini (agy).",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run the authenticated loopback HTTP/SSE copilot daemon (127.0.0.1:8765)",
    )
    parser.add_argument(
        "--host",
        default=None,
        help=f"Daemon listen host (default: {DEFAULT_DAEMON_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Daemon listen port (default: {DEFAULT_DAEMON_PORT})",
    )
    parser.add_argument(
        "--token-path",
        default=None,
        help="Bearer token file path (default: ~/.config/ttrpg-copilot/token, mode 0600)",
    )
    parser.add_argument(
        "--whisper-url",
        default=None,
        help="Optional external whisper-server base URL",
    )
    parser.add_argument(
        "--dir",
        default=str(DEFAULT_CAMPAIGN_DIR),
        help=f"Campaign folder (default: {DEFAULT_CAMPAIGN_DIR})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Antigravity model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--effort",
        choices=["low", "medium", "high", "xhigh"],
        default=None,
        help="Optional reasoning effort override for agy",
    )
    parser.add_argument(
        "--language",
        default="auto",
        help="Whisper language code, e.g. 'en', 'es', or 'auto' (default: auto)",
    )
    parser.add_argument(
        "--app",
        default=",".join(DEFAULT_APP_PATTERNS),
        help="Comma-separated PipeWire app/node substrings to match Discord (default: WEBRTC VoiceEngine,Discord,vesktop)",
    )
    parser.add_argument(
        "--mic",
        default=None,
        help="Optional PipeWire target serial/node name for your microphone (default: system default mic)",
    )
    parser.add_argument(
        "--no-mic",
        action="store_true",
        help="Only capture Discord audio without your microphone",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=45,
        help="Seconds between live Gemini updates (default: 45)",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=DEFAULT_VAD_THRESHOLD,
        help="RMS energy threshold (0-32767) to trigger speech capture (default: 300)",
    )
    parser.add_argument(
        "--record-audio",
        action="store_true",
        help="Also save audio-me.wav, audio-party.wav, and mixed session.mp3 in the session folder",
    )
    parser.add_argument(
        "--whisper-model",
        default=str(DEFAULT_WHISPER_MODEL),
        help=f"Path to GGML Whisper model (default: {DEFAULT_WHISPER_MODEL})",
    )
    parser.add_argument(
        "--list-apps",
        action="store_true",
        help="List currently active PipeWire output audio streams and exit",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify dependencies, model file, and tools, then exit",
    )
    return parser


def run_daemon_mode(args: argparse.Namespace) -> int:
    host = resolve_daemon_host(args.host)
    port = resolve_daemon_port(args.port)
    tok_path = Path(args.token_path).expanduser() if args.token_path else default_token_path()
    whisper_url = resolve_whisper_url(args.whisper_url)

    runner = CopilotDaemonRunner(
        host=host,
        port=port,
        token_path=tok_path,
        whisper_model=Path(args.whisper_model).expanduser(),
        whisper_url=whisper_url,
        language=args.language,
    )

    def handle_sig(_signum: int | None = None, _frame: Any = None) -> None:
        threading.Thread(target=runner.stop, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    print(
        f"[Adstratica Copilot Daemon] Listening on http://{runner.host}:{runner.actual_port} "
        f"(token={runner.token_path})",
        flush=True,
    )
    try:
        runner.serve_forever()
    finally:
        runner.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.daemon:
        return run_daemon_mode(args)

    if args.check:
        return run_self_check(args)

    if args.list_apps:
        apps = list_audio_apps()
        if not apps:
            print("No active PipeWire Stream/Output/Audio nodes found (join a Discord voice channel first).")
        else:
            for app in apps:
                print(
                    f"id={app['id']} state={app['state']} app={app['application.name']!r} "
                    f"node={app['node.name']!r} media={app['media.name']!r}"
                )
        return 0

    agy_bin = resolve_agy_bin()
    if not agy_bin:
        print("Error: 'agy' CLI not found.", file=sys.stderr)
        return 1

    campaign_dir = Path(args.dir).expanduser().resolve()
    campaign_dir.mkdir(parents=True, exist_ok=True)
    session_stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M")
    session_dir = campaign_dir / "sessions" / session_stamp
    session_dir.mkdir(parents=True, exist_ok=True)

    transcript_file = session_dir / "transcript.md"
    transcript_file.write_text(
        f"# TTRPG Session Transcript ({session_stamp})\n\n", encoding="utf-8"
    )

    printer = ConsolePrinter()
    campaign_context = load_campaign_context(campaign_dir)
    if campaign_context:
        printer.print_line(
            f"{ANSI_GREEN}[Context] Loaded campaign context from {campaign_dir}{ANSI_RESET}"
        )
    else:
        printer.print_line(
            f"{ANSI_DIM}[Context] No campaign-context.md found in {campaign_dir} (running transcript-only){ANSI_RESET}"
        )

    whisper = WhisperServerManager(
        model_path=Path(args.whisper_model).expanduser(),
        language=args.language,
        external_url=resolve_whisper_url(args.whisper_url),
    )
    printer.print_line(
        f"{ANSI_CYAN}[Whisper] Starting local GPU server ({Path(args.whisper_model).name})...{ANSI_RESET}"
    )
    try:
        whisper.start()
    except Exception as exc:
        printer.print_line(f"{ANSI_RED}[Whisper] Failed to start: {exc}{ANSI_RESET}")
        return 1
    printer.print_line(
        f"{ANSI_GREEN}[Whisper] Ready on {whisper.url} (language={args.language}){ANSI_RESET}"
    )

    copilot = GeminiCopilot(
        agy_bin=agy_bin,
        model=args.model,
        campaign_dir=campaign_dir,
        session_dir=session_dir,
        campaign_context=campaign_context,
        printer=printer,
        effort=args.effort,
    )

    stop_event = threading.Event()
    transcript_lock = threading.Lock()
    pending_lines: list[str] = []
    flush_event = threading.Event()

    def handle_transcript(speaker: str, text: str) -> None:
        line = f"[{now_hms()}] [{speaker}]: {text}"
        with transcript_lock:
            pending_lines.append(line)
            with transcript_file.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        color = ANSI_CYAN if speaker == "Me" else ANSI_YELLOW
        printer.print_line(f"{color}{line}{ANSI_RESET}")

    app_patterns = [p.strip() for p in args.app.split(",") if p.strip()]
    discord_props = (
        f'{{ node.name="{DISCORD_NODE_NAME}" node.description="TTRPG Copilot Discord Capture" }}'
    )
    discord_cmd = [
        "pw-record",
        "--target",
        "0",
        "--latency",
        "100ms",
        "-P",
        discord_props,
        "--rate",
        str(SAMPLE_RATE),
        "--channels",
        str(CHANNELS),
        "--format",
        "s16",
        "--raw",
        "-",
    ]

    me_wav = session_dir / "audio-me.wav" if args.record_audio else None
    party_wav = session_dir / "audio-party.wav" if args.record_audio else None

    workers: list[AudioCaptureWorker] = []
    party_worker = AudioCaptureWorker(
        speaker_label="Party",
        pw_cmd=discord_cmd,
        vad_threshold=args.vad_threshold,
        whisper_client=whisper,
        on_transcript=handle_transcript,
        printer=printer,
        stop_event=stop_event,
        wav_record_path=party_wav,
    )
    workers.append(party_worker)

    if not args.no_mic:
        mic_cmd = [
            "pw-record",
            "--latency",
            "100ms",
            "--rate",
            str(SAMPLE_RATE),
            "--channels",
            str(CHANNELS),
            "--format",
            "s16",
            "--raw",
            "-",
        ]
        if args.mic:
            mic_cmd = [mic_cmd[0], "--target", args.mic, *mic_cmd[1:]]
        mic_worker = AudioCaptureWorker(
            speaker_label="Me",
            pw_cmd=mic_cmd,
            vad_threshold=args.vad_threshold,
            whisper_client=whisper,
            on_transcript=handle_transcript,
            printer=printer,
            stop_event=stop_event,
            wav_record_path=me_wav,
        )
        workers.append(mic_worker)

    linker = PipeWireLinker(
        patterns=app_patterns,
        capture_node_name=DISCORD_NODE_NAME,
        printer=printer,
        stop_event=stop_event,
    )

    def batch_loop() -> None:
        while not stop_event.is_set():
            triggered = flush_event.wait(timeout=args.interval)
            flush_event.clear()
            if stop_event.is_set():
                break
            with transcript_lock:
                batch = pending_lines[:]
                pending_lines.clear()
            if batch:
                try:
                    copilot.send_transcript_batch(batch)
                except Exception as exc:
                    printer.print_line(
                        f"{ANSI_RED}[Gemini] Update failed (will retry with next batch): {exc}{ANSI_RESET}"
                    )
                    with transcript_lock:
                        pending_lines[0:0] = batch
            elif triggered:
                printer.print_line(f"{ANSI_DIM}[Gemini] No new transcript lines to send.{ANSI_RESET}")

    def request_stop(_signum: int | None = None, _frame: Any = None) -> None:
        stop_event.set()
        flush_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    for w in workers:
        w.start()
    linker.start()
    batch_thread = threading.Thread(target=batch_loop, daemon=True)
    batch_thread.start()

    printer.print_line(
        f"{ANSI_BOLD}Session folder:{ANSI_RESET} {session_dir}\n"
        f"{ANSI_BOLD}Model:{ANSI_RESET} {args.model} | "
        f"{ANSI_BOLD}Update interval:{ANSI_RESET} {args.interval}s\n"
        f"{ANSI_DIM}Commands: type a question + Enter | /flush | /recap | /status | /quit{ANSI_RESET}"
    )

    try:
        while not stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                while not stop_event.is_set():
                    stop_event.wait(1.0)
                break
            cmd = line.strip()
            if not cmd:
                continue
            low = cmd.lower()
            if low in {"/quit", "/exit", "/q"}:
                stop_event.set()
                flush_event.set()
                break
            if low == "/flush":
                flush_event.set()
            elif low == "/status":
                printer.print_line(
                    f"[Status] turns={copilot.turns} conv={copilot.conversation_id or 'not-started'} "
                    f"out_tokens={copilot.total_tokens}"
                )
            elif low == "/recap":
                with transcript_lock:
                    batch = pending_lines[:]
                    pending_lines.clear()
                if batch:
                    try:
                        copilot.send_transcript_batch(batch)
                    except Exception as exc:
                        printer.print_line(f"{ANSI_RED}[Gemini] Flush error: {exc}{ANSI_RESET}")
                try:
                    copilot.generate_recap()
                except Exception as exc:
                    printer.print_line(f"{ANSI_RED}[Gemini] Recap error: {exc}{ANSI_RESET}")
            elif low == "/help":
                printer.print_line(
                    "Commands: /flush (send buffered speech now) | /recap (write session-recap.md) | "
                    "/status | /quit | or type any question."
                )
            else:
                try:
                    copilot.ask(cmd)
                except Exception as exc:
                    printer.print_line(f"{ANSI_RED}[Gemini] Question error: {exc}{ANSI_RESET}")
    finally:
        stop_event.set()
        flush_event.set()
        for w in workers:
            w.stop_proc()
            w.join(timeout=3)
        whisper.stop()

        with transcript_lock:
            remaining = pending_lines[:]
            pending_lines.clear()
        if remaining:
            try:
                printer.print_line(f"{ANSI_DIM}[Gemini] Flushing final {len(remaining)} lines...{ANSI_RESET}")
                copilot.send_transcript_batch(remaining)
            except Exception as exc:
                printer.print_line(f"{ANSI_YELLOW}[Gemini] Final flush skipped: {exc}{ANSI_RESET}")

        if args.record_audio and me_wav is not None and party_wav is not None:
            mix_wavs_to_mp3(me_wav, party_wav, session_dir / "session.mp3", printer)

        printer.print_line(f"{ANSI_GREEN}Stopped cleanly. Notes saved in {session_dir}{ANSI_RESET}")

    return 0

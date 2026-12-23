# stellarica-copilot

A live audio copilot. It captures or receives audio, transcribes it with `whisper-server`, and asks the
`agy` or `claude` CLI for notes, cues, entities, answers and a recap. Python standard library only.

It brings together two versions of the same code:

| From | What |
|---|---|
| [adstratica](https://github.com/stellarica/adstratica) `services/copilot` (with its git history) | Audio capture, whisper client, batch uploads, profiles, HTTP/SSE daemon, terminal app |
| [uma-coach-overlay](https://github.com/stellarica/uma-coach-overlay) `daemon/uma_coach` | Streaming CLI runner, instant cancellation, stricter CLI lockdown, session retry, SSE fan-out |

The game-specific parts of the overlay (packet decoding, coaching prompts, the recommendation format and
turn scheduling) stay in that project. Neither project uses this package yet; see
[Moving the other projects over](#moving-the-other-projects-over).

## Run

Needs Python 3.11+, `ffmpeg`, `whisper-server` (whisper.cpp) with a GGML model, and a logged-in `agy` or
`claude`. PipeWire is only needed to capture audio on the host.

```sh
pipx install .                        # or run from the checkout: python -m stellarica_copilot
stellarica-copilot --check            # what is installed and what is missing
stellarica-copilot --daemon           # HTTP/SSE API on 127.0.0.1:8765
stellarica-copilot                    # terminal app: captures Discord and your microphone
```

The default model is `~/.local/share/ttrpg-copilot/models/ggml-large-v3-turbo-q5_0.bin`; change it with
`--whisper-model`. `deploy/` has a systemd user unit.

## Daemon API

Every request needs `Authorization: Bearer <token>`. The token is in `~/.config/ttrpg-copilot/token`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Version and active sessions |
| `GET, POST /profiles`, `PUT, DELETE /profiles/{id}` | What the copilot pays attention to |
| `GET, POST /sessions` | `{"profileId", "language", "audioSource", "contextText"}` |
| `GET /sessions/{id}/events` | SSE: `transcript`, `notes`, `cues`, `entities`, `progress`, `recap`, `ask`, `ask_delta`, `error` |
| `POST /sessions/{id}/audio` | One chunk of 16 kHz mono PCM or WAV |
| `POST /sessions/{id}/batch-audio` | A whole recording, up to 500 MiB; `GET .../jobs/{job}`, `POST .../jobs/{job}/cancel` |
| `POST /sessions/{id}/flush`, `/recap`, `/stop` | Analyse pending lines; write the recap; end |
| `POST /sessions/{id}/ask` | `{"question"}` waits for the answer |
| same, with `"stream": true` | Returns at once. The answer arrives as `ask_delta` events, then one `ask`. A newer question cancels it |

An `ask_delta` with `"reset": true` means the first CLI failed partway: discard the text so far.

## As a library

```python
from stellarica_copilot import StreamingClient, WhisperServerManager, transcribe_file

transcript = transcribe_file(Path("talk.m4a"), WhisperServerManager())    # timestamped segments, no LLM
for kind, text in StreamingClient().stream("Why?", system="Be brief."):   # streaming, with fallback
    ...
```

## Behaviour worth knowing

- **Untrusted text.** Transcripts can contain anything anyone said, so both CLIs run with no tools, no
  MCP servers, no user settings, and an empty working directory. For `agy` this is stricter than in adstratica.
- **Fallback.** If `agy` fails, `claude` answers. After a quota error the failing CLI is skipped for 15 minutes.
- **Audio.** The daemon does not keep recordings. Decoded copies are temporary and always deleted.

## Settings

| Variable | Meaning |
|---|---|
| `COPILOT_HOST`, `COPILOT_PORT`, `COPILOT_TOKEN_PATH` | Daemon address and token file |
| `COPILOT_WHISPER_URL` | Use a running whisper-server instead of starting one |
| `COPILOT_AGY_BIN`, `COPILOT_CLAUDE_BIN`, `COPILOT_CLAUDE_MODEL` | CLI paths and model |
| `COPILOT_LLM_FALLBACK=none` | Never fall back to `claude` |
| `COPILOT_AGY_QUOTA_COOLDOWN_S` | Seconds to skip a CLI after a quota error (900) |

The old `ADSTRATICA_*` names still work.

## Moving the other projects over

- **adstratica**: existing endpoints, events, port and token file are unchanged, so its server can talk to
  this daemon. It also runs `python -m adstratica_copilot.batch_audio` directly and packages
  `services/copilot` in releases; those paths would have to change to `stellarica_copilot`.
- **uma-coach-overlay**: `uma_coach/llm.py` matches `stellarica_copilot.llm_cli`, and its `EventHub`
  matches `stellarica_copilot.events`.

## Test

```sh
python -m pytest
```

One test uses the real `whisper-server` and `agy` if they are installed, and is skipped otherwise.

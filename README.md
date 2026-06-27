# Hosno

Local voice rescue simulation for the Telli Hackathon in Berlin, June 27.

Team: Qiaoqiao Chen & Batikan Bora Ormanci

## Demo

Hosno shows a denied-network drone loudspeaker workflow:

1. Load an authorized reference voice and save it as a named clone profile.
2. Optionally add procedural reference noise before the clone is created: helicopter chop, radio static, comms bursts, and/or an uploaded external noise file.
3. Generate a new spoken message from a selected profile.
4. Add rotor wash, radio interference, and short signal bursts locally for the playback scene.
5. Compare the clean clone with the simulated battlefield loudspeaker mix.

The app intentionally requires an authorization confirmation before generation. Use voices you own or have permission to use.

## Local Run

The previous working Chatterbox environment on this Mac is reused by default:

```bash
npm install
npm run dev:all
```

Frontend: `http://localhost:3000`

Backend: `http://127.0.0.1:8000`

If you need a different Python interpreter:

```bash
PYTHON_BIN=/path/to/venv/bin/python npm run dev:backend
```

To create a fresh backend environment with Python 3.12:

```bash
python3.12 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
PYTHON_BIN=$PWD/backend/.venv/bin/python npm run dev:backend
```

## Reference Voice

The backend defaults to the local Bati demo reference if present:

```text
/Users/batikanorpava/Documents/chi_android_bati_voice_clone/new_bati_sample/bati_new_reference_dense_24k.wav
```

It also exposes Qiaoqiao's local reference when this file exists:

```text
/Users/batikanorpava/Downloads/Qiaoqiao Voice .m4a
```

You can override it:

```bash
HOSNO_DEFAULT_REFERENCE=/absolute/path/reference.wav npm run dev:backend
```

You can also upload a reference audio file in the UI. The backend converts it to mono 24 kHz WAV, trims silence, and uses it for the current generation.

Clone profiles are stored locally under `backend/uploads/` with metadata showing:

- profile name
- original reference source filename
- processed reference WAV path
- whether helicopter chop, radio static, or short comms bursts were added before cloning
- optional external noise filename and intensity

Those runtime files are ignored by git.

## Engines

The engine selector supports:

- `Chatterbox Turbo`: local Chatterbox Turbo, with automatic fallback to classic Chatterbox if Turbo is unavailable.
- `Chatterbox Classic`: local classic Chatterbox.
- `LiveKit TTS`: optional remote/provider path. Set `LIVEKIT_TTS_COMMAND` to a local command that writes a WAV file to `$HOSNO_TTS_OUT`, or install `livekit-agents[elevenlabs]~=1.5` and set `ELEVEN_API_KEY` plus `LIVEKIT_ELEVEN_VOICE_ID`.
- `Telli Agent`: optional Telli integration slot. The public Telli docs expose agent and call scheduling APIs, not a direct local text-to-WAV clone endpoint, so this mode expects `TELLI_TTS_COMMAND` to write `$HOSNO_TTS_OUT` if you want it to produce local demo audio.

Provider commands receive these environment variables:

```bash
HOSNO_TTS_TEXT="message to speak"
HOSNO_TTS_REFERENCE="/absolute/reference.wav"
HOSNO_TTS_OUT="/absolute/output.wav"
HOSNO_TTS_SEED="2706"
```

The official LiveKit docs describe model selection through LiveKit Inference and provider plugins, including the Python install pattern `uv add "livekit-agents[elevenlabs]~=1.5"` for the ElevenLabs TTS plugin. The official Telli API docs currently document agent retrieval and batch call scheduling workflows.

## Tech

- Next.js frontend
- FastAPI backend
- Resemble AI Chatterbox TTS, with Turbo preferred and classic Chatterbox as fallback
- Optional LiveKit/Telli provider slots
- Local MPS/CPU execution
- Procedural audio scene generation with NumPy and SoundFile

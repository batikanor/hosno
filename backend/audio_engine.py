from __future__ import annotations

import math
import os
import random
import subprocess
import uuid
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import imageio_ffmpeg
import librosa
import numpy as np
import perth
import soundfile as sf
import torch
import torchaudio as ta

if getattr(perth, "PerthImplicitWatermarker", None) is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker


ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated"
UPLOAD_DIR = ROOT / "uploads"
CLONES_DB = UPLOAD_DIR / "voice_clones.json"
DEFAULT_REFERENCE = Path(
    os.environ.get(
        "HOSNO_DEFAULT_REFERENCE",
        "/Users/batikanorpava/Documents/chi_android_bati_voice_clone/new_bati_sample/bati_new_reference_dense_24k.wav",
    )
)
QIAOQIAO_REFERENCE = Path(
    os.environ.get("HOSNO_QIAOQIAO_REFERENCE", "/Users/batikanorpava/Downloads/Qiaoqiao Voice .m4a")
)
QIAOQIAO_PROCESSED_REFERENCE = UPLOAD_DIR / "qiaoqiao_default_reference.wav"
BATI_RUSSIAN_REFERENCE = Path(
    os.environ.get(
        "HOSNO_BATI_RUSSIAN_REFERENCE",
        "/Users/batikanorpava/Downloads/bati-russian-accent-attempt-1.m4a",
    )
)
BATI_RUSSIAN_PROCESSED_REFERENCE = UPLOAD_DIR / "bati_russian_accent_reference.wav"
BATI_RUSSIAN_2_REFERENCE = Path(
    os.environ.get("HOSNO_BATI_RUSSIAN_2_REFERENCE", "/Users/batikanorpava/Downloads/bati russian 2.m4a")
)
BATI_RUSSIAN_2_PROCESSED_REFERENCE = UPLOAD_DIR / "bati_russian_accent_2_reference.wav"
BATI_RUSSIAN_3_REFERENCE = Path(
    os.environ.get("HOSNO_BATI_RUSSIAN_3_REFERENCE", "/Users/batikanorpava/Downloads/Bati russian 3.m4a")
)
BATI_RUSSIAN_3_PROCESSED_REFERENCE = UPLOAD_DIR / "bati_russian_accent_3_reference.wav"
BATI_RUSSIAN_4_REFERENCE = Path(
    os.environ.get("HOSNO_BATI_RUSSIAN_4_REFERENCE", "/Users/batikanorpava/Downloads/Bati russian 4.m4a")
)
BATI_RUSSIAN_4_PROCESSED_REFERENCE = UPLOAD_DIR / "bati_russian_accent_4_reference.wav"

SAMPLE_RATE = 24_000


@dataclass(frozen=True)
class GenerationResult:
    clean_path: Path
    mix_path: Path
    reference_path: Path
    engine: str
    device: str
    duration_seconds: float
    timeline: list[dict[str, object]]


@dataclass(frozen=True)
class VoiceClone:
    id: str
    name: str
    reference_path: Path
    original_source: str
    created_at: str
    military_noise: bool
    military_intensity: float
    helicopter_noise: bool
    helicopter_distance: float
    helicopter_movement: float
    helicopter_blade_speed: float
    helicopter_loudness: float
    radio_noise: bool
    burst_noise: bool
    external_noise_name: str | None
    external_noise_intensity: float

    def to_api(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "referencePath": str(self.reference_path),
            "referenceUrl": f"/api/clones/{self.id}/audio",
            "originalSource": self.original_source,
            "createdAt": self.created_at,
            "militaryNoise": self.military_noise,
            "militaryIntensity": self.military_intensity,
            "helicopterNoise": self.helicopter_noise,
            "helicopterDistance": self.helicopter_distance,
            "helicopterMovement": self.helicopter_movement,
            "helicopterBladeSpeed": self.helicopter_blade_speed,
            "helicopterLoudness": self.helicopter_loudness,
            "radioNoise": self.radio_noise,
            "burstNoise": self.burst_noise,
            "externalNoiseName": self.external_noise_name,
            "externalNoiseIntensity": self.external_noise_intensity,
        }


class ModelCache:
    def __init__(self) -> None:
        self._lock = Lock()
        self._classic = None
        self._turbo = None

    @staticmethod
    def device() -> str:
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def get(self, prefer_turbo: bool) -> tuple[object, str]:
        with self._lock:
            device = self.device()
            if prefer_turbo:
                try:
                    if self._turbo is None:
                        from chatterbox.tts_turbo import ChatterboxTurboTTS

                        self._turbo = ChatterboxTurboTTS.from_pretrained(device=device)
                    return self._turbo, "chatterbox-turbo"
                except Exception:
                    pass

            if self._classic is None:
                from chatterbox.tts import ChatterboxTTS

                self._classic = ChatterboxTTS.from_pretrained(device=device)
            return self._classic, "chatterbox"


MODEL_CACHE = ModelCache()


def ensure_dirs() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def convert_to_wav(source: Path, target: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-vn",
            str(target),
        ],
        check=True,
    )


def trim_and_normalize_reference(source: Path, target: Path) -> Path:
    ensure_dirs()
    converted = target.with_suffix(".converted.wav")
    convert_to_wav(source, converted)
    audio, sr = sf.read(converted, always_2d=False)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"Expected {SAMPLE_RATE} Hz, got {sr} Hz")
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    trimmed, _ = librosa.effects.trim(audio, top_db=34)
    if trimmed.size < int(6.5 * SAMPLE_RATE):
        trimmed = audio

    max_len = int(22.0 * SAMPLE_RATE)
    if trimmed.size > max_len:
        trimmed = highest_energy_window(trimmed, max_len)

    peak = float(np.max(np.abs(trimmed))) if trimmed.size else 0.0
    if peak > 0:
        trimmed = 0.92 * trimmed / peak

    sf.write(target, trimmed, SAMPLE_RATE)
    converted.unlink(missing_ok=True)
    return target


def read_mono_24k(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


def write_normalized(path: Path, audio: np.ndarray) -> None:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = 0.92 * audio / peak
    sf.write(path, audio.astype(np.float32), SAMPLE_RATE)


def contaminate_reference(
    clean_reference: Path,
    output: Path,
    add_helicopter_noise: bool,
    add_radio_noise: bool,
    add_burst_noise: bool,
    military_intensity: float,
    helicopter_distance: float,
    helicopter_movement: float,
    helicopter_blade_speed: float,
    helicopter_loudness: float,
    external_noise: Path | None,
    external_noise_intensity: float,
) -> Path:
    audio = read_mono_24k(clean_reference)
    total = len(audio)
    if total == 0:
        raise RuntimeError("Reference audio is empty after conversion.")

    mix = audio.copy()
    if add_helicopter_noise:
        mix = mix + realistic_helicopter_bed(
            total=total,
            sr=SAMPLE_RATE,
            intensity=military_intensity,
            distance=helicopter_distance,
            movement=helicopter_movement,
            blade_speed=helicopter_blade_speed,
            loudness=helicopter_loudness,
        )
    if add_radio_noise:
        mix = mix + radio_static(total, SAMPLE_RATE, military_intensity) * 0.82
    if add_burst_noise:
        pings, _ = short_interference(total, SAMPLE_RATE, military_intensity)
        mix = mix + pings

    if external_noise is not None:
        noise = read_mono_24k(external_noise)
        if noise.size:
            repeats = int(math.ceil(total / noise.size))
            bed = np.tile(noise, repeats)[:total]
            bed_peak = float(np.max(np.abs(bed))) if bed.size else 0.0
            if bed_peak > 0:
                bed = bed / bed_peak
            mix = mix + bed * (0.03 + 0.22 * external_noise_intensity)

    write_normalized(output, mix)
    return output


def load_clone_records() -> list[dict[str, object]]:
    ensure_dirs()
    if not CLONES_DB.exists():
        return []
    return json.loads(CLONES_DB.read_text(encoding="utf-8"))


def save_clone_records(records: list[dict[str, object]]) -> None:
    ensure_dirs()
    CLONES_DB.write_text(json.dumps(records, indent=2), encoding="utf-8")


def default_clone() -> VoiceClone | None:
    if not DEFAULT_REFERENCE.exists():
        return None
    return VoiceClone(
        id="default-bati",
        name="Bati local reference",
        reference_path=DEFAULT_REFERENCE,
        original_source=DEFAULT_REFERENCE.name,
        created_at="local-default",
        military_noise=False,
        military_intensity=0.0,
        helicopter_noise=False,
        helicopter_distance=0.5,
        helicopter_movement=0.5,
        helicopter_blade_speed=0.5,
        helicopter_loudness=0.5,
        radio_noise=False,
        burst_noise=False,
        external_noise_name=None,
        external_noise_intensity=0.0,
    )


def built_in_clone(
    clone_id: str,
    name: str,
    source: Path,
    processed: Path,
) -> VoiceClone | None:
    if not source.exists():
        return None
    ensure_dirs()
    if not processed.exists():
        trim_and_normalize_reference(source, processed)
    return VoiceClone(
        id=clone_id,
        name=name,
        reference_path=processed,
        original_source=source.name,
        created_at="local-default",
        military_noise=False,
        military_intensity=0.0,
        helicopter_noise=False,
        helicopter_distance=0.5,
        helicopter_movement=0.5,
        helicopter_blade_speed=0.5,
        helicopter_loudness=0.5,
        radio_noise=False,
        burst_noise=False,
        external_noise_name=None,
        external_noise_intensity=0.0,
    )


def qiaoqiao_clone() -> VoiceClone | None:
    return built_in_clone(
        clone_id="default-qiaoqiao",
        name="Qiaoqiao local reference",
        source=QIAOQIAO_REFERENCE,
        processed=QIAOQIAO_PROCESSED_REFERENCE,
    )


def bati_russian_clone() -> VoiceClone | None:
    return built_in_clone(
        clone_id="default-bati-russian",
        name="Bati Russian accent",
        source=BATI_RUSSIAN_REFERENCE,
        processed=BATI_RUSSIAN_PROCESSED_REFERENCE,
    )


def bati_russian_2_clone() -> VoiceClone | None:
    return built_in_clone(
        clone_id="default-bati-russian-2",
        name="Bati Russian accent 2",
        source=BATI_RUSSIAN_2_REFERENCE,
        processed=BATI_RUSSIAN_2_PROCESSED_REFERENCE,
    )


def bati_russian_3_clone() -> VoiceClone | None:
    return built_in_clone(
        clone_id="default-bati-russian-3",
        name="Bati Russian accent 3",
        source=BATI_RUSSIAN_3_REFERENCE,
        processed=BATI_RUSSIAN_3_PROCESSED_REFERENCE,
    )


def bati_russian_4_clone() -> VoiceClone | None:
    return built_in_clone(
        clone_id="default-bati-russian-4",
        name="Bati Russian accent 4",
        source=BATI_RUSSIAN_4_REFERENCE,
        processed=BATI_RUSSIAN_4_PROCESSED_REFERENCE,
    )


def list_voice_clones() -> list[VoiceClone]:
    clones: list[VoiceClone] = []
    default = default_clone()
    if default:
        clones.append(default)
    qiaoqiao = qiaoqiao_clone()
    if qiaoqiao:
        clones.append(qiaoqiao)
    bati_russian = bati_russian_clone()
    if bati_russian:
        clones.append(bati_russian)
    bati_russian_2 = bati_russian_2_clone()
    if bati_russian_2:
        clones.append(bati_russian_2)
    bati_russian_3 = bati_russian_3_clone()
    if bati_russian_3:
        clones.append(bati_russian_3)
    bati_russian_4 = bati_russian_4_clone()
    if bati_russian_4:
        clones.append(bati_russian_4)
    for record in load_clone_records():
        helicopter_noise = bool(record.get("helicopterNoise", record.get("militaryNoise", False)))
        radio_noise = bool(record.get("radioNoise", record.get("militaryNoise", False)))
        burst_noise = bool(record.get("burstNoise", record.get("militaryNoise", False)))
        helicopter_distance = float(record.get("helicopterDistance", 0.5))
        helicopter_movement = float(record.get("helicopterMovement", 0.5))
        helicopter_blade_speed = float(record.get("helicopterBladeSpeed", 0.5))
        helicopter_loudness = float(record.get("helicopterLoudness", 0.5))
        clones.append(
            VoiceClone(
                id=str(record["id"]),
                name=str(record["name"]),
                reference_path=Path(str(record["referencePath"])),
                original_source=str(record["originalSource"]),
                created_at=str(record["createdAt"]),
                military_noise=bool(record["militaryNoise"]),
                military_intensity=float(record["militaryIntensity"]),
                helicopter_noise=helicopter_noise,
                helicopter_distance=helicopter_distance,
                helicopter_movement=helicopter_movement,
                helicopter_blade_speed=helicopter_blade_speed,
                helicopter_loudness=helicopter_loudness,
                radio_noise=radio_noise,
                burst_noise=burst_noise,
                external_noise_name=(
                    str(record["externalNoiseName"]) if record.get("externalNoiseName") else None
                ),
                external_noise_intensity=float(record["externalNoiseIntensity"]),
            )
        )
    return clones


def get_voice_clone(clone_id: str | None) -> VoiceClone | None:
    if not clone_id:
        return default_clone()
    for clone in list_voice_clones():
        if clone.id == clone_id:
            return clone
    return None


def create_voice_clone(
    name: str,
    source_path: Path | None,
    source_name: str | None,
    add_helicopter_noise: bool,
    add_radio_noise: bool,
    add_burst_noise: bool,
    military_intensity: float,
    helicopter_distance: float,
    helicopter_movement: float,
    helicopter_blade_speed: float,
    helicopter_loudness: float,
    external_noise: Path | None,
    external_noise_name: str | None,
    external_noise_intensity: float,
) -> VoiceClone:
    ensure_dirs()
    clone_id = uuid.uuid4().hex[:12]
    raw_source = source_path if source_path else DEFAULT_REFERENCE
    if raw_source is None or not raw_source.exists():
        raise FileNotFoundError("No reference audio supplied and default reference is missing.")

    clean_reference = UPLOAD_DIR / f"reference_clean_{clone_id}.wav"
    processed_reference = UPLOAD_DIR / f"reference_clone_{clone_id}.wav"
    trim_and_normalize_reference(raw_source, clean_reference)
    contaminate_reference(
        clean_reference=clean_reference,
        output=processed_reference,
        add_helicopter_noise=add_helicopter_noise,
        add_radio_noise=add_radio_noise,
        add_burst_noise=add_burst_noise,
        military_intensity=military_intensity,
        helicopter_distance=helicopter_distance,
        helicopter_movement=helicopter_movement,
        helicopter_blade_speed=helicopter_blade_speed,
        helicopter_loudness=helicopter_loudness,
        external_noise=external_noise,
        external_noise_intensity=external_noise_intensity,
    )
    military_noise = add_helicopter_noise or add_radio_noise or add_burst_noise

    clone = VoiceClone(
        id=clone_id,
        name=name.strip() or f"Clone {clone_id}",
        reference_path=processed_reference,
        original_source=source_name or raw_source.name,
        created_at=datetime.now(timezone.utc).isoformat(),
        military_noise=military_noise,
        military_intensity=military_intensity,
        helicopter_noise=add_helicopter_noise,
        helicopter_distance=helicopter_distance,
        helicopter_movement=helicopter_movement,
        helicopter_blade_speed=helicopter_blade_speed,
        helicopter_loudness=helicopter_loudness,
        radio_noise=add_radio_noise,
        burst_noise=add_burst_noise,
        external_noise_name=external_noise_name,
        external_noise_intensity=external_noise_intensity,
    )
    records = load_clone_records()
    records.append(
        {
            "id": clone.id,
            "name": clone.name,
            "referencePath": str(clone.reference_path),
            "originalSource": clone.original_source,
            "createdAt": clone.created_at,
            "militaryNoise": clone.military_noise,
            "militaryIntensity": clone.military_intensity,
            "helicopterNoise": clone.helicopter_noise,
            "helicopterDistance": clone.helicopter_distance,
            "helicopterMovement": clone.helicopter_movement,
            "helicopterBladeSpeed": clone.helicopter_blade_speed,
            "helicopterLoudness": clone.helicopter_loudness,
            "radioNoise": clone.radio_noise,
            "burstNoise": clone.burst_noise,
            "externalNoiseName": clone.external_noise_name,
            "externalNoiseIntensity": clone.external_noise_intensity,
        }
    )
    save_clone_records(records)
    return clone


def delete_voice_clone(clone_id: str) -> bool:
    if clone_id == "default-bati":
        return False
    records = load_clone_records()
    next_records = [record for record in records if record.get("id") != clone_id]
    if len(next_records) == len(records):
        return False
    save_clone_records(next_records)
    return True


def highest_energy_window(audio: np.ndarray, target_len: int) -> np.ndarray:
    if audio.size <= target_len:
        return audio
    frame = int(0.05 * SAMPLE_RATE)
    hop = int(0.025 * SAMPLE_RATE)
    padded = np.pad(audio, (frame // 2, frame // 2), mode="constant")
    rms = []
    for start in range(0, max(1, len(padded) - frame), hop):
        chunk = padded[start : start + frame]
        rms.append(float(np.sqrt(np.mean(chunk * chunk) + 1e-12)))
    window_frames = max(1, int(target_len / hop))
    energy = np.convolve(np.asarray(rms, dtype=np.float32), np.ones(window_frames), mode="valid")
    start_sample = int(np.argmax(energy) * hop)
    return audio[start_sample : start_sample + target_len]


def synthesize(
    text: str,
    reference_path: Path,
    prefer_turbo: bool,
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
    seed: int,
) -> tuple[Path, str, str]:
    ensure_dirs()
    model, engine = MODEL_CACHE.get(prefer_turbo)
    set_generation_seed(seed)
    clean_path = GENERATED_DIR / f"clone_{uuid.uuid4().hex}.wav"
    kwargs = {
        "audio_prompt_path": str(reference_path),
        "exaggeration": exaggeration,
        "cfg_weight": cfg_weight,
        "temperature": temperature,
    }
    wav = model.generate(text, **kwargs)
    ta.save(str(clean_path), wav.cpu(), model.sr)
    normalize_file(clean_path)
    return clean_path, engine, MODEL_CACHE.device()


def synthesize_with_command(
    command: str,
    engine: str,
    text: str,
    reference_path: Path,
    seed: int,
) -> tuple[Path, str, str]:
    ensure_dirs()
    clean_path = GENERATED_DIR / f"{engine}_{uuid.uuid4().hex}.wav"
    env = os.environ.copy()
    env.update(
        {
            "HOSNO_TTS_TEXT": text,
            "HOSNO_TTS_REFERENCE": str(reference_path),
            "HOSNO_TTS_OUT": str(clean_path),
            "HOSNO_TTS_SEED": str(seed),
        }
    )
    subprocess.run(command, shell=True, check=True, env=env)
    if not clean_path.exists():
        raise RuntimeError(f"{engine} command did not create {clean_path.name}.")
    normalize_file(clean_path)
    return clean_path, engine, "remote"


def synthesize_livekit(
    text: str,
    reference_path: Path,
    seed: int,
) -> tuple[Path, str, str]:
    command = os.environ.get("LIVEKIT_TTS_COMMAND", "").strip()
    if command:
        return synthesize_with_command(command, "livekit-command", text, reference_path, seed)

    voice_id = os.environ.get("LIVEKIT_ELEVEN_VOICE_ID", "").strip()
    if not voice_id:
        raise RuntimeError(
            "LiveKit mode needs LIVEKIT_TTS_COMMAND or LIVEKIT_ELEVEN_VOICE_ID with ELEVEN_API_KEY. "
            "Chatterbox Turbo and Classic still run locally without those keys."
        )

    try:
        clean_path = asyncio.run(synthesize_livekit_elevenlabs(text=text, voice_id=voice_id))
    except ImportError as exc:
        raise RuntimeError(
            'LiveKit ElevenLabs mode requires `livekit-agents[elevenlabs]~=1.5` in the backend Python environment.'
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"LiveKit TTS failed: {exc}") from exc

    normalize_file(clean_path)
    return clean_path, "livekit-elevenlabs", "remote"


async def synthesize_livekit_elevenlabs(text: str, voice_id: str) -> Path:
    from livekit.plugins import elevenlabs

    ensure_dirs()
    model = os.environ.get("LIVEKIT_ELEVEN_MODEL", "eleven_multilingual_v2")
    tts = elevenlabs.TTS(voice_id=voice_id, model=model)
    stream = tts.synthesize(text)
    chunks: list[np.ndarray] = []
    sample_rate = SAMPLE_RATE
    async for event in stream:
        frame = event.frame
        sample_rate = int(getattr(frame, "sample_rate", sample_rate))
        channels = int(getattr(frame, "num_channels", 1))
        data = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        chunks.append(data)

    if not chunks:
        raise RuntimeError("LiveKit TTS returned no audio frames.")

    audio = np.concatenate(chunks)
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)

    clean_path = GENERATED_DIR / f"livekit_{uuid.uuid4().hex}.wav"
    sf.write(clean_path, audio.astype(np.float32), SAMPLE_RATE)
    return clean_path


def synthesize_telli(
    text: str,
    reference_path: Path,
    seed: int,
) -> tuple[Path, str, str]:
    command = os.environ.get("TELLI_TTS_COMMAND", "").strip()
    if command:
        return synthesize_with_command(command, "telli-command", text, reference_path, seed)

    raise RuntimeError(
        "Telli mode is wired as an optional provider slot, but the public Telli API docs expose agent/call "
        "workflows rather than a local text-to-WAV voice-clone endpoint. Set TELLI_TTS_COMMAND to a local "
        "script that writes $HOSNO_TTS_OUT, or use Chatterbox Turbo/Classic for the offline demo."
    )


def set_generation_seed(seed: int) -> None:
    safe_seed = int(seed) % (2**31 - 1)
    random.seed(safe_seed)
    np.random.seed(safe_seed)
    torch.manual_seed(safe_seed)
    if torch.backends.mps.is_available() and hasattr(torch, "mps"):
        try:
            torch.mps.manual_seed(safe_seed)
        except Exception:
            pass


def normalize_file(path: Path) -> None:
    audio, sr = sf.read(path, always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    trimmed, _ = librosa.effects.trim(audio, top_db=42)
    if trimmed.size:
        audio = trimmed
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = 0.9 * audio / peak
    sf.write(path, audio, sr)


def battlefield_mix(clean_path: Path, intensity: float) -> tuple[Path, list[dict[str, object]], float]:
    clean, sr = sf.read(clean_path, always_2d=False)
    clean = np.asarray(clean, dtype=np.float32)
    if clean.ndim > 1:
        clean = clean.mean(axis=1)
    if sr != SAMPLE_RATE:
        clean = librosa.resample(clean, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    duration = max(4.5, clean.size / sr + 2.0)
    total = int(duration * sr)
    voice = np.pad(clean, (int(0.65 * sr), max(0, total - clean.size - int(0.65 * sr))))
    voice = voice[:total]

    bed = helicopter_bed(total, sr, intensity)
    radio = radio_static(total, sr, intensity)
    pings, ping_times = short_interference(total, sr, intensity)
    mix = voice * 0.88 + bed + radio + pings
    mix = drone_loudspeaker(mix, sr)
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0:
        mix = 0.94 * mix / peak

    mix_path = GENERATED_DIR / f"battlefield_{uuid.uuid4().hex}.wav"
    sf.write(mix_path, mix.astype(np.float32), sr)

    timeline = [
        {"start": 0.0, "end": round(duration, 2), "label": "rotor wash", "kind": "environment"},
        {"start": 0.65, "end": round(0.65 + clean.size / sr, 2), "label": "authorized cloned voice", "kind": "voice"},
        {"start": 0.0, "end": round(duration, 2), "label": "radio interference", "kind": "signal"},
    ]
    for idx, start in enumerate(ping_times, start=1):
        timeline.append(
            {
                "start": round(start, 2),
                "end": round(start + 0.18, 2),
                "label": f"short comms noise {idx}",
                "kind": "signal",
            }
        )
    timeline.sort(key=lambda row: float(row["start"]))
    return mix_path, timeline, duration


def helicopter_bed(total: int, sr: int, intensity: float) -> np.ndarray:
    t = np.arange(total, dtype=np.float32) / sr
    approach = 0.72 + 0.28 * np.sin(2 * math.pi * 0.055 * t + 0.4)
    doppler = 1.0 + 0.045 * np.sin(2 * math.pi * 0.11 * t)
    blade_rate = 21.0 * doppler
    phase = np.cumsum(blade_rate) / sr

    blade_wave = np.sin(2 * math.pi * phase)
    chop = np.maximum(blade_wave, 0.0) ** 0.18
    chop += 0.45 * (np.maximum(np.sin(2 * math.pi * phase + 2.0), 0.0) ** 0.28)
    chop = 2.0 * chop - 0.7

    body = (
        0.62 * np.sin(2 * math.pi * 42.0 * doppler * t)
        + 0.28 * np.sin(2 * math.pi * 76.0 * doppler * t + 0.8)
    )
    wash_seed = np.random.default_rng(7).normal(0.0, 1.0, total).astype(np.float32)
    smooth = np.convolve(wash_seed, np.ones(220, dtype=np.float32) / 220.0, mode="same")
    air_wash = smooth * (0.4 + 0.6 * np.maximum(np.sin(2 * math.pi * phase), 0.0))

    bed = approach * (0.95 * chop + 0.85 * body + 0.38 * air_wash)
    return (0.024 + 0.075 * intensity) * bed.astype(np.float32)


def realistic_helicopter_bed(
    total: int,
    sr: int,
    intensity: float,
    distance: float,
    movement: float,
    blade_speed: float,
    loudness: float,
) -> np.ndarray:
    t = np.arange(total, dtype=np.float32) / sr
    distance = float(np.clip(distance, 0.0, 1.0))
    movement = float(np.clip(movement, 0.0, 1.0))
    blade_speed = float(np.clip(blade_speed, 0.0, 1.0))
    loudness = float(np.clip(loudness, 0.0, 1.0))

    base_rate = 15.5 + 15.0 * blade_speed
    pass_rate = 0.025 + 0.12 * movement
    approach = 0.68 + (0.12 + 0.26 * movement) * np.sin(2 * math.pi * pass_rate * t + 0.35)
    doppler = 1.0 + (0.012 + 0.065 * movement) * np.sin(2 * math.pi * (0.055 + 0.08 * movement) * t)
    blade_rate = base_rate * doppler
    phase = np.cumsum(blade_rate) / sr

    blade = np.sin(2 * math.pi * phase)
    chop = np.maximum(blade, 0.0) ** (0.12 + 0.2 * distance)
    chop += 0.56 * (np.maximum(np.sin(2 * math.pi * phase + 2.05), 0.0) ** 0.24)
    chop += 0.22 * (np.maximum(np.sin(2 * math.pi * phase + 4.12), 0.0) ** 0.3)
    chop = 2.1 * chop - 0.95

    low_body = (
        0.72 * np.sin(2 * math.pi * (34.0 + 18.0 * blade_speed) * doppler * t)
        + 0.35 * np.sin(2 * math.pi * (68.0 + 32.0 * blade_speed) * doppler * t + 0.9)
        + 0.18 * np.sin(2 * math.pi * 118.0 * doppler * t + 1.6)
    )

    rng = np.random.default_rng(29)
    wash_seed = rng.normal(0.0, 1.0, total).astype(np.float32)
    wash_width = max(36, int(sr * (0.003 + 0.018 * distance)))
    air_wash = np.convolve(
        wash_seed,
        np.ones(wash_width, dtype=np.float32) / wash_width,
        mode="same",
    )
    air_wash *= 0.35 + 0.65 * np.maximum(np.sin(2 * math.pi * phase), 0.0)

    far_muffle = 0.35 + 0.65 * (1.0 - distance)
    near_thump = 0.25 + 0.85 * (1.0 - distance)
    bed = approach * (
        (0.78 + 0.46 * far_muffle) * chop
        + near_thump * low_body
        + (0.28 + 0.34 * distance) * air_wash
    )
    return (0.018 + 0.12 * intensity * loudness) * bed.astype(np.float32)


def radio_static(total: int, sr: int, intensity: float) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, total).astype(np.float32)
    b = np.ones(64, dtype=np.float32) / 64.0
    smoothed = np.convolve(noise, b, mode="same")
    hiss = noise - smoothed
    gate = np.zeros(total, dtype=np.float32)
    for start_s, end_s in [(0.2, 0.55), (2.35, 2.75), (4.2, 4.75), (6.0, 6.35)]:
        start = min(total, int(start_s * sr))
        end = min(total, int(end_s * sr))
        if end > start:
            gate[start:end] = np.hanning((end - start) * 2)[: end - start]
    return hiss * gate * (0.018 + 0.05 * intensity)


def short_interference(total: int, sr: int, intensity: float) -> tuple[np.ndarray, list[float]]:
    t = np.arange(total, dtype=np.float32) / sr
    out = np.zeros(total, dtype=np.float32)
    starts = [1.15, 3.55, 5.65]
    used_starts: list[float] = []
    for start_s in starts:
        start = int(start_s * sr)
        length = int(0.18 * sr)
        end = min(total, start + length)
        if end <= start:
            continue
        local = t[: end - start]
        burst = np.sin(2 * math.pi * 1100 * local) + 0.45 * np.sin(2 * math.pi * 1720 * local)
        out[start:end] += burst * np.hanning(end - start) * (0.018 + 0.035 * intensity)
        used_starts.append(start_s)
    return out, used_starts


def drone_loudspeaker(audio: np.ndarray, sr: int) -> np.ndarray:
    emphasized = audio - np.concatenate(([0.0], audio[:-1])) * 0.74
    return np.tanh(emphasized * 1.85).astype(np.float32)


def generate_demo(
    text: str,
    uploaded_reference: Path | None,
    clone_id: str | None,
    mode: str,
    intensity: float,
    exaggeration: float,
    cfg_weight: float,
    temperature: float,
    seed: int,
) -> GenerationResult:
    ensure_dirs()
    if uploaded_reference:
        reference = trim_and_normalize_reference(
            uploaded_reference,
            UPLOAD_DIR / f"reference_{uuid.uuid4().hex}.wav",
        )
    elif clone := get_voice_clone(clone_id):
        reference = clone.reference_path
    elif DEFAULT_REFERENCE.exists():
        reference = DEFAULT_REFERENCE
    else:
        raise FileNotFoundError(
            "No reference audio supplied and HOSNO_DEFAULT_REFERENCE does not exist."
        )

    normalized_mode = mode.strip().lower()
    if normalized_mode in {"turbo", "classic"}:
        clean_path, engine, device = synthesize(
            text=text,
            reference_path=reference,
            prefer_turbo=normalized_mode == "turbo",
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
            seed=seed,
        )
    elif normalized_mode == "livekit":
        clean_path, engine, device = synthesize_livekit(
            text=text,
            reference_path=reference,
            seed=seed,
        )
    elif normalized_mode == "telli":
        clean_path, engine, device = synthesize_telli(
            text=text,
            reference_path=reference,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported engine mode: {mode}")

    mix_path, timeline, duration = battlefield_mix(clean_path, intensity)
    return GenerationResult(
        clean_path=clean_path,
        mix_path=mix_path,
        reference_path=reference,
        engine=engine,
        device=device,
        duration_seconds=duration,
        timeline=timeline,
    )

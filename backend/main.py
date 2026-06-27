from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

try:
    from .audio_engine import (
        DEFAULT_REFERENCE,
        GENERATED_DIR,
        UPLOAD_DIR,
        create_voice_clone,
        delete_voice_clone,
        generate_demo,
        get_voice_clone,
        list_voice_clones,
    )
except ImportError:
    from audio_engine import (
        DEFAULT_REFERENCE,
        GENERATED_DIR,
        UPLOAD_DIR,
        create_voice_clone,
        delete_voice_clone,
        generate_demo,
        get_voice_clone,
        list_voice_clones,
    )


app = FastAPI(title="Hosno Local Voice Rescue Demo", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=GENERATED_DIR), name="media")
app.mount("/refs", StaticFiles(directory=UPLOAD_DIR), name="refs")


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "ok": True,
        "defaultReferenceExists": DEFAULT_REFERENCE.exists(),
        "defaultReference": str(DEFAULT_REFERENCE),
        "message": "Model loads lazily on first generation request.",
    }


@app.get("/api/clones")
def clones() -> dict[str, object]:
    return {"clones": [clone.to_api() for clone in list_voice_clones()]}


@app.get("/api/clones/{clone_id}/audio")
def clone_audio(clone_id: str) -> FileResponse:
    clone = get_voice_clone(clone_id)
    if not clone or not clone.reference_path.exists():
        raise HTTPException(status_code=404, detail="Reference audio not found.")
    return FileResponse(clone.reference_path, media_type="audio/wav", filename=clone.reference_path.name)


@app.post("/api/clones")
async def create_clone(
    name: str = Form(""),
    consent: bool = Form(False),
    add_helicopter_noise: bool = Form(False),
    add_radio_noise: bool = Form(False),
    add_burst_noise: bool = Form(False),
    military_intensity: float = Form(0.45),
    helicopter_distance: float = Form(0.45),
    helicopter_movement: float = Form(0.55),
    helicopter_blade_speed: float = Form(0.55),
    helicopter_loudness: float = Form(0.70),
    external_noise_intensity: float = Form(0.35),
    reference: UploadFile | None = File(None),
    external_noise: UploadFile | None = File(None),
) -> dict[str, object]:
    if not consent:
        raise HTTPException(
            status_code=400,
            detail="Creating a clone profile requires confirmation that the reference is authorized for this simulated demo.",
        )

    uploaded_reference: Path | None = None
    reference_name: str | None = None
    if reference and reference.filename:
        suffix = Path(reference.filename).suffix or ".audio"
        uploaded_reference = UPLOAD_DIR / f"source_{uuid.uuid4().hex}{suffix}"
        with uploaded_reference.open("wb") as handle:
            shutil.copyfileobj(reference.file, handle)
        reference_name = reference.filename

    uploaded_noise: Path | None = None
    noise_name: str | None = None
    if external_noise and external_noise.filename:
        suffix = Path(external_noise.filename).suffix or ".audio"
        uploaded_noise = UPLOAD_DIR / f"noise_{uuid.uuid4().hex}{suffix}"
        with uploaded_noise.open("wb") as handle:
            shutil.copyfileobj(external_noise.file, handle)
        noise_name = external_noise.filename

    try:
        clone = create_voice_clone(
            name=name,
            source_path=uploaded_reference,
            source_name=reference_name,
            add_helicopter_noise=add_helicopter_noise,
            add_radio_noise=add_radio_noise,
            add_burst_noise=add_burst_noise,
            military_intensity=max(0.0, min(1.0, military_intensity)),
            helicopter_distance=max(0.0, min(1.0, helicopter_distance)),
            helicopter_movement=max(0.0, min(1.0, helicopter_movement)),
            helicopter_blade_speed=max(0.0, min(1.0, helicopter_blade_speed)),
            helicopter_loudness=max(0.0, min(1.0, helicopter_loudness)),
            external_noise=uploaded_noise,
            external_noise_name=noise_name,
            external_noise_intensity=max(0.0, min(1.0, external_noise_intensity)),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"clone": clone.to_api()}


@app.delete("/api/clones/{clone_id}")
def remove_clone(clone_id: str) -> dict[str, object]:
    deleted = delete_voice_clone(clone_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Clone was not found or cannot be deleted.")
    return {"ok": True}


@app.post("/api/generate")
async def generate(
    text: str = Form(...),
    consent: bool = Form(False),
    clone_id: str = Form("default-bati"),
    mode: str = Form("turbo"),
    intensity: float = Form(0.72),
    exaggeration: float = Form(0.45),
    cfg_weight: float = Form(0.35),
    temperature: float = Form(0.75),
    seed: int = Form(2706),
    reference: UploadFile | None = File(None),
) -> dict[str, object]:
    if not consent:
        raise HTTPException(
            status_code=400,
            detail="Voice generation requires confirmation that the reference is authorized for this simulated demo.",
        )
    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required.")
    if len(text) > 420:
        raise HTTPException(status_code=400, detail="Keep the demo line under 420 characters.")

    uploaded_path: Path | None = None
    if reference and reference.filename:
        suffix = Path(reference.filename).suffix or ".audio"
        uploaded_path = UPLOAD_DIR / f"upload_{uuid.uuid4().hex}{suffix}"
        with uploaded_path.open("wb") as handle:
            shutil.copyfileobj(reference.file, handle)

    try:
        result = generate_demo(
            text=text,
            uploaded_reference=uploaded_path,
            clone_id=clone_id,
            mode=mode,
            intensity=max(0.0, min(1.0, intensity)),
            exaggeration=max(0.0, min(1.5, exaggeration)),
            cfg_weight=max(0.0, min(1.0, cfg_weight)),
            temperature=max(0.05, min(1.5, temperature)),
            seed=max(0, min(2_147_483_646, seed)),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "cleanUrl": f"/media/{result.clean_path.name}",
        "mixUrl": f"/media/{result.mix_path.name}",
        "engine": result.engine,
        "device": result.device,
        "durationSeconds": result.duration_seconds,
        "reference": str(result.reference_path),
        "timeline": result.timeline,
        "notice": "Simulated authorized voice clone for a hackathon rescue scenario.",
    }

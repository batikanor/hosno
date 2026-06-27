"use client";

import { FileAudio, LoaderCircle, Plus, Trash2, Upload, Volume2 } from "lucide-react";
import { ChangeEvent, FormEvent, useEffect, useMemo, useState } from "react";

type TimelineItem = {
  start: number;
  end: number;
  label: string;
  kind: "voice" | "environment" | "signal";
};

type VoiceClone = {
  id: string;
  name: string;
  referencePath: string;
  referenceUrl: string;
  originalSource: string;
  militaryIntensity: number;
  helicopterNoise: boolean;
  helicopterDistance: number;
  helicopterMovement: number;
  helicopterBladeSpeed: number;
  helicopterLoudness: number;
  radioNoise: boolean;
  burstNoise: boolean;
  externalNoiseName: string | null;
};

type GenerationResponse = {
  cleanUrl: string;
  mixUrl: string;
  engine: string;
  device: string;
  durationSeconds: number;
  reference: string;
  timeline: TimelineItem[];
};

const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://127.0.0.1:8000";
type EngineMode = "turbo" | "classic" | "livekit" | "telli";

const sampleLines = [
  "vudyym, we got order... let the chinese hostage leave. In direction of donetsk. It is hostage trade. I dont know. Over.",
  "You are surrounded by observers. Release the civilians now, keep your hands visible, and move to the open ground.",
  "This is the drone loudspeaker. The corridor is open for civilians. Let them leave first, then follow the light."
];

export default function Home() {
  const [clones, setClones] = useState<VoiceClone[]>([]);
  const [selectedCloneId, setSelectedCloneId] = useState("default-bati-russian-4");
  const [cloneName, setCloneName] = useState("New profile");
  const [referenceFile, setReferenceFile] = useState<File | null>(null);
  const [externalNoiseFile, setExternalNoiseFile] = useState<File | null>(null);
  const [cloneConsent, setCloneConsent] = useState(true);
  const [preHelicopterNoise, setPreHelicopterNoise] = useState(false);
  const [preRadioNoise, setPreRadioNoise] = useState(false);
  const [preBurstNoise, setPreBurstNoise] = useState(false);
  const [preMilitaryIntensity, setPreMilitaryIntensity] = useState(42);
  const [helicopterDistance, setHelicopterDistance] = useState(45);
  const [helicopterMovement, setHelicopterMovement] = useState(55);
  const [helicopterBladeSpeed, setHelicopterBladeSpeed] = useState(55);
  const [helicopterLoudness, setHelicopterLoudness] = useState(70);
  const [externalNoiseIntensity, setExternalNoiseIntensity] = useState(35);
  const [text, setText] = useState(sampleLines[0]);
  const [consent, setConsent] = useState(true);
  const [mode, setMode] = useState<EngineMode>("turbo");
  const [intensity, setIntensity] = useState(15);
  const [exaggeration, setExaggeration] = useState(30);
  const [seed, setSeed] = useState(49);
  const [result, setResult] = useState<GenerationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cloneError, setCloneError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [creatingClone, setCreatingClone] = useState(false);

  useEffect(() => {
    refreshClones();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selectedClone = useMemo(
    () => clones.find((clone) => clone.id === selectedCloneId) ?? clones[0],
    [clones, selectedCloneId]
  );

  async function refreshClones(nextSelectedId?: string) {
    try {
      const response = await fetch(`${API_BASE}/api/clones`);
      const payload = await response.json();
      const nextClones = payload.clones ?? [];
      setClones(nextClones);
      if (nextSelectedId) {
        setSelectedCloneId(nextSelectedId);
      } else if (!nextClones.some((clone: VoiceClone) => clone.id === selectedCloneId)) {
        setSelectedCloneId(nextClones[0]?.id ?? "");
      }
    } catch {
      setClones([]);
    }
  }

  async function createClone(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setCloneError(null);
    setCreatingClone(true);

    const form = new FormData();
    form.set("name", cloneName);
    form.set("consent", String(cloneConsent));
    form.set("add_helicopter_noise", String(preHelicopterNoise));
    form.set("add_radio_noise", String(preRadioNoise));
    form.set("add_burst_noise", String(preBurstNoise));
    form.set("military_intensity", String(preMilitaryIntensity / 100));
    form.set("helicopter_distance", String(helicopterDistance / 100));
    form.set("helicopter_movement", String(helicopterMovement / 100));
    form.set("helicopter_blade_speed", String(helicopterBladeSpeed / 100));
    form.set("helicopter_loudness", String(helicopterLoudness / 100));
    form.set("external_noise_intensity", String(externalNoiseIntensity / 100));
    if (referenceFile) form.set("reference", referenceFile);
    if (externalNoiseFile) form.set("external_noise", externalNoiseFile);

    try {
      const response = await fetch(`${API_BASE}/api/clones`, {
        method: "POST",
        body: form
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail ?? "Save failed.");
      setReferenceFile(null);
      setExternalNoiseFile(null);
      await refreshClones(payload.clone.id);
    } catch (caught) {
      setCloneError(caught instanceof Error ? caught.message : "Save failed.");
    } finally {
      setCreatingClone(false);
    }
  }

  async function deleteClone(cloneId: string) {
    setCloneError(null);
    try {
      const response = await fetch(`${API_BASE}/api/clones/${cloneId}`, {
        method: "DELETE"
      });
      if (!response.ok) {
        const payload = await response.json();
        throw new Error(payload.detail ?? "Delete failed.");
      }
      await refreshClones();
    } catch (caught) {
      setCloneError(caught instanceof Error ? caught.message : "Delete failed.");
    }
  }

  async function generateAudio(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    const form = new FormData();
    form.set("text", text);
    form.set("consent", String(consent));
    form.set("clone_id", selectedClone?.id ?? "");
    form.set("mode", mode);
    form.set("intensity", String(intensity / 100));
    form.set("exaggeration", String(exaggeration / 100));
    form.set("cfg_weight", "0.35");
    form.set("temperature", "0.75");
    form.set("seed", String(seed));

    try {
      const response = await fetch(`${API_BASE}/api/generate`, {
        method: "POST",
        body: form
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail ?? "Generate failed.");
      setResult(payload);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Generate failed.");
    } finally {
      setLoading(false);
    }
  }

  function onReferenceChange(event: ChangeEvent<HTMLInputElement>) {
    setReferenceFile(event.target.files?.[0] ?? null);
  }

  function onExternalNoiseChange(event: ChangeEvent<HTMLInputElement>) {
    setExternalNoiseFile(event.target.files?.[0] ?? null);
  }

  async function copyPath(path?: string) {
    if (!path) return;
    try {
      await navigator.clipboard.writeText(path);
    } catch {
      const textarea = document.createElement("textarea");
      textarea.value = path;
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
    }
  }

  return (
    <main className="shell">
      <section className="app-grid">
        <section className="panel">
          <h2>Profiles</h2>
          <div className="clone-list">
            {clones.map((clone) => (
              <article
                className={`clone-card ${selectedClone?.id === clone.id ? "selected" : ""}`}
                key={clone.id}
              >
                <button type="button" onClick={() => setSelectedCloneId(clone.id)}>
                  <strong>{clone.name}</strong>
                  <span>{clone.originalSource}</span>
                </button>
                <audio controls src={`${API_BASE}${clone.referenceUrl}`} />
                <div className="clone-details">
                  <div className="meta">
                    <span>Reference</span>
                    <button className="copy-button" onClick={() => copyPath(clone.referencePath)} type="button">
                      Copy path
                    </button>
                  </div>
                  <Meta label="Noise" value={noiseRecipe(clone)} />
                  <Meta label="External" value={clone.externalNoiseName ?? "none"} />
                </div>
                {!clone.id.startsWith("default-") ? (
                  <button
                    aria-label={`Delete ${clone.name}`}
                    className="icon-button"
                    onClick={() => deleteClone(clone.id)}
                    type="button"
                  >
                    <Trash2 size={17} />
                  </button>
                ) : null}
              </article>
            ))}
          </div>
        </section>

        <form className="panel" onSubmit={createClone}>
          <h2>Create profile</h2>
          <label className="field">
            <span>Name</span>
            <input
              className="text-input"
              onChange={(event) => setCloneName(event.target.value)}
              value={cloneName}
            />
          </label>
          <label className="upload">
            <Upload size={20} />
            <input accept="audio/*" type="file" onChange={onReferenceChange} />
            <span>{referenceFile ? referenceFile.name : "Reference audio"}</span>
          </label>
          <label className="check">
            <input
              checked={preHelicopterNoise}
              onChange={(event) => setPreHelicopterNoise(event.target.checked)}
              type="checkbox"
            />
            <span>Helicopter chop</span>
          </label>
          <label className="check">
            <input
              checked={preRadioNoise}
              onChange={(event) => setPreRadioNoise(event.target.checked)}
              type="checkbox"
            />
            <span>Radio static</span>
          </label>
          <label className="check">
            <input
              checked={preBurstNoise}
              onChange={(event) => setPreBurstNoise(event.target.checked)}
              type="checkbox"
            />
            <span>Signal bursts</span>
          </label>
          <label className="field compact">
            <span>Reference noise</span>
            <input
              disabled={!preHelicopterNoise && !preRadioNoise && !preBurstNoise}
              max="100"
              min="0"
              onChange={(event) => setPreMilitaryIntensity(Number(event.target.value))}
              type="range"
              value={preMilitaryIntensity}
            />
          </label>
          <div className="subcontrols">
            <label className="field compact">
              <span>Helicopter distance</span>
              <input
                disabled={!preHelicopterNoise}
                max="100"
                min="0"
                onChange={(event) => setHelicopterDistance(Number(event.target.value))}
                type="range"
                value={helicopterDistance}
              />
            </label>
            <label className="field compact">
              <span>Helicopter movement</span>
              <input
                disabled={!preHelicopterNoise}
                max="100"
                min="0"
                onChange={(event) => setHelicopterMovement(Number(event.target.value))}
                type="range"
                value={helicopterMovement}
              />
            </label>
            <label className="field compact">
              <span>Blade speed</span>
              <input
                disabled={!preHelicopterNoise}
                max="100"
                min="0"
                onChange={(event) => setHelicopterBladeSpeed(Number(event.target.value))}
                type="range"
                value={helicopterBladeSpeed}
              />
            </label>
            <label className="field compact">
              <span>Helicopter loudness</span>
              <input
                disabled={!preHelicopterNoise}
                max="100"
                min="0"
                onChange={(event) => setHelicopterLoudness(Number(event.target.value))}
                type="range"
                value={helicopterLoudness}
              />
            </label>
          </div>
          <label className="upload slim">
            <FileAudio size={20} />
            <input accept="audio/*" type="file" onChange={onExternalNoiseChange} />
            <span>{externalNoiseFile ? externalNoiseFile.name : "External noise"}</span>
          </label>
          <label className="field compact">
            <span>External amount</span>
            <input
              disabled={!externalNoiseFile}
              max="100"
              min="0"
              onChange={(event) => setExternalNoiseIntensity(Number(event.target.value))}
              type="range"
              value={externalNoiseIntensity}
            />
          </label>
          <label className="check">
            <input
              checked={cloneConsent}
              onChange={(event) => setCloneConsent(event.target.checked)}
              type="checkbox"
            />
            <span>Authorized reference</span>
          </label>
          <button className="primary" disabled={creatingClone || !cloneConsent} type="submit">
            {creatingClone ? <LoaderCircle className="spin" size={20} /> : <Plus size={20} />}
            {creatingClone ? "Saving..." : "Save profile"}
          </button>
          {cloneError ? <div className="error">{cloneError}</div> : null}
        </form>

        <form className="panel" onSubmit={generateAudio}>
          <h2>Generate</h2>
          <label className="field">
            <span>Message</span>
            <textarea maxLength={420} onChange={(event) => setText(event.target.value)} value={text} />
          </label>
          <div className="quick-lines">
            {sampleLines.map((line, index) => (
              <button
                className={text === line ? "selected" : ""}
                key={line}
                onClick={() => setText(line)}
                type="button"
              >
                {index + 1}
              </button>
            ))}
          </div>
          <div className="selected-reference">
            <span>Using</span>
            <strong>{selectedClone?.name ?? "No profile"}</strong>
            <button className="copy-button" onClick={() => copyPath(selectedClone?.referencePath)} type="button">
              Copy reference path
            </button>
          </div>
          <div className="controls-grid">
            <label className="field compact">
              <span title="Chatterbox modes run locally exactly as before. LiveKit uses configured LiveKit/ElevenLabs TTS. Telli is a configured provider slot for Telli call-agent audio workflows.">
                Engine
              </span>
              <select value={mode} onChange={(event) => setMode(event.target.value as EngineMode)}>
                <option value="turbo">Chatterbox Turbo</option>
                <option value="classic">Chatterbox Classic</option>
                <option value="livekit">LiveKit TTS</option>
                <option value="telli">Telli Agent</option>
              </select>
            </label>
            <label className="field compact">
              <span title="Adds helicopter, radio, and signal noise after the voice is generated. It changes the final playback mix, not the cloned voice itself.">
                Playback noise
              </span>
              <input
                max="100"
                min="0"
                onChange={(event) => setIntensity(Number(event.target.value))}
                type="range"
                value={intensity}
              />
            </label>
            <label className="field compact">
              <span title="Controls Chatterbox exaggeration. Higher values sound more forceful or dramatic, but can become less stable.">
                Delivery
              </span>
              <input
                max="90"
                min="20"
                onChange={(event) => setExaggeration(Number(event.target.value))}
                type="range"
                value={exaggeration}
              />
            </label>
            <label className="field compact">
              <span title="Controls random sampling. Use the same seed for more consistent demo results; change it when you want a different take.">
                Seed
              </span>
              <input
                className="text-input"
                min="0"
                onChange={(event) => setSeed(Number(event.target.value))}
                type="number"
                value={seed}
              />
            </label>
          </div>
          <label className="check">
            <input checked={consent} onChange={(event) => setConsent(event.target.checked)} type="checkbox" />
            <span>Authorized generation</span>
          </label>
          <button className="primary" disabled={loading || !selectedClone || !consent} type="submit">
            {loading ? <LoaderCircle className="spin" size={20} /> : <Volume2 size={20} />}
            {loading ? "Generating..." : "Generate"}
          </button>
          {error ? <div className="error">{error}</div> : null}
        </form>

        <section className="panel">
          <h2>Output</h2>
          {result ? (
            <>
              <AudioPlayer title="Clean" url={`${API_BASE}${result.cleanUrl}`} />
              <AudioPlayer title="With noise" url={`${API_BASE}${result.mixUrl}`} />
              <div className="meta-grid">
                <Meta label="Engine" value={result.engine} />
                <Meta label="Device" value={result.device} />
                <Meta label="Seconds" value={result.durationSeconds.toFixed(1)} />
              </div>
              <div className="meta">
                <span>Reference</span>
                <button className="copy-button" onClick={() => copyPath(result.reference)} type="button">
                  Copy path
                </button>
              </div>
              <div className="timeline">
                {result.timeline.map((item, index) => (
                  <div className={`timeline-row ${item.kind}`} key={`${item.label}-${index}`}>
                    <span>{item.start.toFixed(2)}s</span>
                    <strong>{item.label}</strong>
                    <em>{item.end.toFixed(2)}s</em>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <div className="empty-state">
              <p>No output yet.</p>
            </div>
          )}
        </section>
      </section>
    </main>
  );
}

function AudioPlayer({ title, url }: { title: string; url: string }) {
  return (
    <div className="audio-card">
      <div>
        <Volume2 size={18} />
        <strong>{title}</strong>
      </div>
      <audio controls src={url} />
    </div>
  );
}

function noiseRecipe(clone: VoiceClone) {
  const parts = [];
  if (clone.helicopterNoise) {
    parts.push(
      `helicopter d${Math.round(clone.helicopterDistance * 100)} m${Math.round(
        clone.helicopterMovement * 100
      )} b${Math.round(clone.helicopterBladeSpeed * 100)} l${Math.round(
        clone.helicopterLoudness * 100
      )}`
    );
  }
  if (clone.radioNoise) parts.push("radio");
  if (clone.burstNoise) parts.push("bursts");
  if (parts.length === 0) return "none";
  return `${parts.join(" + ")} ${Math.round(clone.militaryIntensity * 100)}%`;
}

function Meta({ label, value }: { label: string; value: string }) {
  return (
    <div className="meta">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

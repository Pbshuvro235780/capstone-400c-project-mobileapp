import { useEffect, useRef, useState } from "react";

const EMOJI = { Angry: "😠", Happy: "😄", Neutral: "😐", Sad: "😢", Surprise: "😲" };
const LABELS = Object.keys(EMOJI);

function clientId() {                                   // anonymous id -> private history, no login needed
  let id = localStorage.getItem("ser_client_id");
  if (!id) {
    id = (crypto.randomUUID && crypto.randomUUID()) || Math.random().toString(36).slice(2) + Date.now().toString(36);
    localStorage.setItem("ser_client_id", id);
  }
  return id;
}
const HEADERS = { "X-Client-Id": clientId() };

async function api(path, opts = {}) {
  const r = await fetch(`/api${path}`, { ...opts, headers: { ...HEADERS, ...(opts.headers || {}) } });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `Request failed (${r.status})`);
  return data;
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [info, setInfo] = useState(null);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [recording, setRecording] = useState(false);
  const [saveAudio, setSaveAudio] = useState(false);
  const recRef = useRef(null);
  const chunks = useRef([]);

  const loadHistory = () => api("/predictions/").then((d) => setHistory(d.results || [])).catch(() => {});
  useEffect(() => {
    api("/health/").then(setHealth).catch(() => setHealth({ status: "down" }));
    api("/model-info/").then(setInfo).catch(() => {});
    loadHistory();
  }, []);

  async function submit(blob, name) {
    setBusy(true); setError(""); setResult(null);
    const fd = new FormData();
    fd.append("audio", blob, name);
    fd.append("save_audio", String(saveAudio));
    try { setResult(await api("/predict/", { method: "POST", body: fd })); loadHistory(); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function startRec() {
    setError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Microphone needs https or localhost. You can still upload an audio file."); return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      chunks.current = [];
      rec.ondataavailable = (e) => chunks.current.push(e.data);
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const type = rec.mimeType || "audio/webm";
        submit(new Blob(chunks.current, { type }), `recording.${type.includes("mp4") ? "m4a" : "webm"}`);
      };
      rec.start(); recRef.current = rec; setRecording(true);
    } catch { setError("Could not access the microphone (permission denied?)."); }
  }
  const stopRec = () => { recRef.current?.stop(); setRecording(false); };

  async function sendFeedback(label) {
    try { setResult(await api(`/predictions/${result.id}/feedback/`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ label }) }));
      loadHistory(); } catch (e) { setError(e.message); }
  }

  const model = health?.model;
  return (
    <div className="wrap">
      <h1>🎙️ Bangla Speech Emotion Recognition</h1>
      <p className="sub">Say any sentence. The model guesses one of 5 emotions: Angry, Happy, Neutral, Sad, Surprise.</p>

      {health?.status === "down" && <div className="banner err">Backend is not reachable.</div>}
      {model && !model.loaded && <div className="banner err">Model not loaded: {model.detail}</div>}
      {model?.dummy && <div className="banner warn">⚠️ DEMO MODE: this is a placeholder model, predictions are NOT real.</div>}

      <div className="card">
        <div className="row">
          {!recording
            ? <button onClick={startRec} disabled={busy}>● Record</button>
            : <button className="rec" onClick={stopRec}>■ Stop &amp; analyse</button>}
          <label className="ghost"><input type="file" accept="audio/*" hidden disabled={busy}
            onChange={(e) => e.target.files[0] && submit(e.target.files[0], e.target.files[0].name)} />
            <span className="chip">⬆ Upload audio file</span></label>
        </div>
        <p className="mut"><label><input type="checkbox" checked={saveAudio} onChange={(e) => setSaveAudio(e.target.checked)} />{" "}
          Allow saving my audio to help improve the model (optional)</label></p>
        {busy && <p className="mut">Analysing…</p>}
        {error && <div className="banner err">{error}</div>}
      </div>

      {result && (
        <div className="card">
          <div className="row"><span className="big">{EMOJI[result.predicted]}</span>
            <div><div className="label">{result.predicted}</div>
              <div className="mut">confidence {(result.confidence * 100).toFixed(0)}% · {result.duration_s}s · {result.latency_ms} ms · {result.model_version}</div></div></div>
          {result.low_confidence && <div className="banner warn" style={{ marginTop: 12 }}>The model is not sure about this one. Treat the result with care.</div>}
          <div style={{ marginTop: 12 }}>
            {Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
              <div className="bar" key={k}><span className="name">{EMOJI[k]} {k}</span>
                <span className="track"><span className="fill" style={{ width: `${v * 100}%`, display: "block" }} /></span>
                <span className="pct">{(v * 100).toFixed(0)}%</span></div>))}
          </div>
          <p className="mut" style={{ marginBottom: 0 }}>Was this wrong? Tell us the real emotion:</p>
          {LABELS.map((l) => <button key={l} className={"chip" + (result.user_label === l ? " on" : "")} onClick={() => sendFeedback(l)}>{EMOJI[l]} {l}</button>)}
        </div>
      )}

      <div className="card">
        <b>Your recent analyses</b>
        {history.length === 0 ? <p className="mut">Nothing yet.</p> : (
          <table><thead><tr><th>When</th><th>Result</th><th>Conf.</th><th>Your label</th></tr></thead>
            <tbody>{history.map((h) => (
              <tr key={h.id}><td>{new Date(h.created_at).toLocaleString()}</td>
                <td>{EMOJI[h.predicted]} {h.predicted}</td><td>{(h.confidence * 100).toFixed(0)}%</td>
                <td>{h.user_label ? `${EMOJI[h.user_label]} ${h.user_label}` : "—"}</td></tr>))}</tbody></table>)}
      </div>
      {info && !info.dummy && (
        <p className="mut">Model: {info.version}{info.ensemble_active ? " + classical SVM (ensemble)" : ""}
          {info.cv_accuracy ? ` · cross-validated accuracy ${(info.cv_accuracy * 100).toFixed(0)}% on unseen speakers` : ""}
          {info.reported_test_accuracy ? ` · test accuracy ${(((info.ensemble_active && info.reported_ensemble_accuracy) || info.reported_test_accuracy) * 100).toFixed(0)}% on 4 unseen speakers` : ""}
          {info.expected_new_speaker_accuracy ? ` · expect ${info.expected_new_speaker_accuracy}` : ""}.</p>)}
    </div>
  );
}

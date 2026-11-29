import { useCallback, useEffect, useState } from "react";
import {
  ActivityIndicator, Platform, Pressable, ScrollView, StatusBar, StyleSheet, Switch, Text, TextInput, View, useColorScheme,
} from "react-native";
import AsyncStorage from "@react-native-async-storage/async-storage";
import {
  AudioModule, RecordingPresets, setAudioModeAsync, useAudioRecorder, useAudioRecorderState,
} from "expo-audio";

const EMOJI = { Angry: "😠", Happy: "😄", Neutral: "😐", Sad: "😢", Surprise: "😲" };
const LABELS = Object.keys(EMOJI);
const KEY_URL = "ser_server_url";
const KEY_CID = "ser_client_id";
const MIN_MS = 700;
const DEFAULT_URL = (process.env.EXPO_PUBLIC_API_URL || "").replace(/\/+$/, "");   // baked into the APK at build time

const newId = () => Math.random().toString(36).slice(2) + Date.now().toString(36);

async function api(base, clientId, path, opts = {}, timeoutMs = 60000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(`${base.replace(/\/+$/, "")}/api${path}`, {
      ...opts, signal: ctrl.signal, headers: { "X-Client-Id": clientId, ...(opts.headers || {}) },
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `Request failed (${r.status})`);
    return data;
  } catch (e) {
    if (e.name === "AbortError") throw new Error("The server did not answer in time.");
    if (String(e.message).includes("Network request failed"))
      throw new Error("Cannot reach the server. Check the address and that the phone is on the same Wi-Fi as the PC.");
    throw e;
  } finally { clearTimeout(timer); }
}

export default function App() {
  const dark = useColorScheme() === "dark";
  const c = dark
    ? { bg: "#0f1117", card: "#181b24", ink: "#e8eaf0", mut: "#9aa3b2", line: "#2a2f3c" }
    : { bg: "#f6f7fb", card: "#ffffff", ink: "#1c2030", mut: "#6b7280", line: "#e5e7eb" };
  const ACC = "#4f46e5", BAD = "#dc2626", OK = "#16a34a";

  const [serverUrl, setServerUrl] = useState("");
  const [draftUrl, setDraftUrl] = useState("");
  const [clientId, setClientId] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const [ready, setReady] = useState(false);

  const [health, setHealth] = useState(null);
  const [info, setInfo] = useState(null);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saveAudio, setSaveAudio] = useState(false);

  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const rs = useAudioRecorderState(recorder);

  // ---- first start: load saved server address + anonymous client id ----
  useEffect(() => {
    (async () => {
      let cid = await AsyncStorage.getItem(KEY_CID);
      if (!cid) { cid = newId(); await AsyncStorage.setItem(KEY_CID, cid); }
      const url = (await AsyncStorage.getItem(KEY_URL)) || DEFAULT_URL;
      setClientId(cid); setServerUrl(url); setDraftUrl(url);
      setShowSettings(!url); setReady(true);
    })();
  }, []);

  const refresh = useCallback(async () => {
    if (!serverUrl || !clientId) return;
    try {
      setHealth(await api(serverUrl, clientId, "/health/", {}, 8000));
      setInfo(await api(serverUrl, clientId, "/model-info/", {}, 8000).catch(() => null));
      const h = await api(serverUrl, clientId, "/predictions/", {}, 8000);
      setHistory(h.results || []);
    } catch { setHealth({ status: "down" }); }
  }, [serverUrl, clientId]);
  useEffect(() => { if (ready) refresh(); }, [ready, refresh]);

  async function saveServer() {
    const url = draftUrl.trim().replace(/\/+$/, "");
    if (!/^https?:\/\//i.test(url)) { setError("Address must start with http:// or https://"); return; }
    await AsyncStorage.setItem(KEY_URL, url); setServerUrl(url); setShowSettings(false); setError("");
  }

  async function startRecording() {
    setError(""); setResult(null);
    try {
      const perm = await AudioModule.requestRecordingPermissionsAsync();
      if (!perm.granted) { setError("Microphone permission was denied. Enable it in the phone settings."); return; }
      await setAudioModeAsync({ playsInSilentMode: true, allowsRecording: true });
      await recorder.prepareToRecordAsync();
      recorder.record();
    } catch (e) { setError("Could not start recording: " + e.message); }
  }

  async function stopAndAnalyse() {
    try {
      const ms = rs.durationMillis || 0;
      await recorder.stop();
      const uri = recorder.uri;
      if (!uri) { setError("No recording was produced. Try again."); return; }
      if (ms && ms < MIN_MS) { setError("Too short. Please speak for at least one second."); return; }
      await submit(uri);
    } catch (e) { setError(e.message); }
  }

  async function submit(uri) {
    setBusy(true); setError("");
    const fd = new FormData();
    fd.append("audio", { uri, name: "recording.m4a", type: "audio/mp4" });
    fd.append("save_audio", String(saveAudio));
    try {
      setResult(await api(serverUrl, clientId, "/predict/", { method: "POST", body: fd }, 90000));
      refresh();
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }

  async function sendFeedback(label) {
    try {
      setResult(await api(serverUrl, clientId, `/predictions/${result.id}/feedback/`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ label }),
      }));
      refresh();
    } catch (e) { setError(e.message); }
  }

  if (!ready) return <View style={[s.center, { backgroundColor: c.bg }]}><ActivityIndicator /></View>;
  const model = health?.model;
  const recording = !!rs.isRecording;

  const Banner = ({ kind, children }) => (
    <View style={[s.banner, { backgroundColor: kind === "err" ? "#fee2e2" : "#fef3c7" }]}>
      <Text style={{ color: kind === "err" ? "#991b1b" : "#92400e", fontSize: 13 }}>{children}</Text>
    </View>
  );

  return (
    <View style={[s.root, { backgroundColor: c.bg }]}>
      <StatusBar barStyle={dark ? "light-content" : "dark-content"} />
      <ScrollView contentContainerStyle={s.scroll} keyboardShouldPersistTaps="handled">
        <View style={s.rowBetween}>
          <Text style={[s.title, { color: c.ink }]}>🎙️ Bangla Emotion</Text>
          <Pressable onPress={() => setShowSettings((v) => !v)}><Text style={{ fontSize: 22 }}>⚙️</Text></Pressable>
        </View>
        <Text style={{ color: c.mut, marginBottom: 12 }}>Say any sentence. The model guesses: Angry, Happy, Neutral, Sad or Surprise.</Text>

        {showSettings && (
          <View style={[s.card, { backgroundColor: c.card, borderColor: c.line }]}>
            <Text style={{ color: c.ink, fontWeight: "700", marginBottom: 6 }}>Server address</Text>
            <Text style={{ color: c.mut, fontSize: 12, marginBottom: 8 }}>
              Normally built into the app. Change it only if your server address changed (e.g. a new tunnel link).
            </Text>
            <TextInput value={draftUrl} onChangeText={setDraftUrl} autoCapitalize="none" autoCorrect={false}
              keyboardType="url" placeholder="http://192.168.1.10:8080" placeholderTextColor={c.mut}
              style={[s.input, { color: c.ink, borderColor: c.line }]} />
            <Pressable style={[s.btn, { backgroundColor: ACC }]} onPress={saveServer}><Text style={s.btnText}>Save</Text></Pressable>
          </View>
        )}

        {health?.status === "down" && <Banner kind="err">Server not reachable. Open ⚙️ and check the address.</Banner>}
        {model && !model.loaded && <Banner kind="err">Model not loaded on the server.</Banner>}
        {model?.dummy && <Banner kind="warn">⚠️ DEMO MODE: placeholder model, predictions are NOT real.</Banner>}

        <View style={[s.card, { backgroundColor: c.card, borderColor: c.line, alignItems: "center" }]}>
          <Pressable disabled={busy || !serverUrl} onPress={recording ? stopAndAnalyse : startRecording}
            style={[s.micBtn, { backgroundColor: recording ? BAD : ACC, opacity: busy || !serverUrl ? 0.5 : 1 }]}>
            <Text style={{ fontSize: 40 }}>{recording ? "■" : "🎤"}</Text>
          </Pressable>
          <Text style={{ color: c.ink, marginTop: 10, fontWeight: "600" }}>
            {busy ? "Analysing…" : recording ? `Recording… ${((rs.durationMillis || 0) / 1000).toFixed(1)}s (tap to stop)` : "Tap to record"}
          </Text>
          <View style={[s.rowBetween, { marginTop: 14, width: "100%" }]}>
            <Text style={{ color: c.mut, fontSize: 12, flex: 1, paddingRight: 8 }}>Allow saving my audio to help improve the model (optional)</Text>
            <Switch value={saveAudio} onValueChange={setSaveAudio} />
          </View>
          {busy && <ActivityIndicator style={{ marginTop: 10 }} />}
        </View>

        {!!error && <Banner kind="err">{error}</Banner>}

        {result && (
          <View style={[s.card, { backgroundColor: c.card, borderColor: c.line }]}>
            <View style={{ flexDirection: "row", alignItems: "center" }}>
              <Text style={{ fontSize: 46, marginRight: 12 }}>{EMOJI[result.predicted]}</Text>
              <View style={{ flex: 1 }}>
                <Text style={{ color: c.ink, fontSize: 26, fontWeight: "800" }}>{result.predicted}</Text>
                <Text style={{ color: c.mut, fontSize: 12 }}>
                  confidence {(result.confidence * 100).toFixed(0)}% · {result.duration_s}s · {result.latency_ms} ms
                </Text>
              </View>
            </View>
            {result.low_confidence && <Banner kind="warn">The model is not sure about this one. Treat it with care.</Banner>}
            <View style={{ marginTop: 10 }}>
              {Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                <View key={k} style={s.barRow}>
                  <Text style={{ width: 92, color: c.ink, fontSize: 13 }}>{EMOJI[k]} {k}</Text>
                  <View style={[s.track, { backgroundColor: c.line }]}><View style={{ width: `${v * 100}%`, height: "100%", backgroundColor: ACC }} /></View>
                  <Text style={{ width: 44, textAlign: "right", color: c.mut, fontSize: 12 }}>{(v * 100).toFixed(0)}%</Text>
                </View>
              ))}
            </View>
            <Text style={{ color: c.mut, fontSize: 12, marginTop: 10 }}>Wrong? Tell us the real emotion:</Text>
            <View style={{ flexDirection: "row", flexWrap: "wrap" }}>
              {LABELS.map((l) => (
                <Pressable key={l} onPress={() => sendFeedback(l)}
                  style={[s.chip, { borderColor: result.user_label === l ? OK : c.line, backgroundColor: result.user_label === l ? OK : "transparent" }]}>
                  <Text style={{ color: result.user_label === l ? "#fff" : c.ink, fontSize: 13 }}>{EMOJI[l]} {l}</Text>
                </Pressable>
              ))}
            </View>
          </View>
        )}

        <View style={[s.card, { backgroundColor: c.card, borderColor: c.line }]}>
          <Text style={{ color: c.ink, fontWeight: "700", marginBottom: 6 }}>Your recent analyses</Text>
          {history.length === 0 ? <Text style={{ color: c.mut }}>Nothing yet.</Text> : history.slice(0, 15).map((h) => (
            <View key={h.id} style={[s.histRow, { borderColor: c.line }]}>
              <Text style={{ color: c.ink, flex: 1 }}>{EMOJI[h.predicted]} {h.predicted} · {(h.confidence * 100).toFixed(0)}%</Text>
              <Text style={{ color: c.mut, fontSize: 12 }}>{h.user_label ? `you: ${h.user_label}` : new Date(h.created_at).toLocaleTimeString()}</Text>
            </View>
          ))}
        </View>

        {info && !info.dummy && (
          <Text style={{ color: c.mut, fontSize: 12, textAlign: "center" }}>
            Model: {info.version}{info.ensemble_active ? " + classical SVM" : ""}
            {info.reported_test_accuracy ? ` · test accuracy ${(info.reported_test_accuracy * 100).toFixed(0)}% on 4 unseen speakers` : ""}
            {info.expected_new_speaker_accuracy ? ` · expect ${info.expected_new_speaker_accuracy}` : ""}.
          </Text>
        )}
      </ScrollView>
    </View>
  );
}

const s = StyleSheet.create({
  root: { flex: 1, paddingTop: Platform.select({ ios: 56, android: (StatusBar.currentHeight || 24) + 8 }) },
  scroll: { padding: 16, paddingBottom: 60 },
  center: { flex: 1, alignItems: "center", justifyContent: "center" },
  rowBetween: { flexDirection: "row", alignItems: "center", justifyContent: "space-between" },
  title: { fontSize: 24, fontWeight: "800" },
  card: { borderWidth: 1, borderRadius: 14, padding: 16, marginBottom: 14 },
  banner: { padding: 10, borderRadius: 10, marginBottom: 12 },
  input: { borderWidth: 1, borderRadius: 10, padding: 10, fontSize: 15, marginBottom: 10 },
  btn: { borderRadius: 10, padding: 12, alignItems: "center" },
  btnText: { color: "#fff", fontWeight: "700" },
  micBtn: { width: 110, height: 110, borderRadius: 55, alignItems: "center", justifyContent: "center" },
  barRow: { flexDirection: "row", alignItems: "center", marginVertical: 4 },
  track: { flex: 1, height: 12, borderRadius: 6, overflow: "hidden", marginHorizontal: 8 },
  chip: { borderWidth: 1, borderRadius: 999, paddingVertical: 6, paddingHorizontal: 12, marginRight: 6, marginTop: 6 },
  histRow: { flexDirection: "row", alignItems: "center", paddingVertical: 8, borderBottomWidth: StyleSheet.hairlineWidth },
});

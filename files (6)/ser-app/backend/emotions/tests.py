import io, wave
import numpy as np
from django.test import TestCase, override_settings
from rest_framework.test import APIClient
from .services import audio as A
from .services.predictor import reset_predictor

def make_wav(seconds=2.0, freq=220.0, amp=0.3, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    x = (amp * np.sin(2 * np.pi * freq * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    pcm = (x * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm)
    buf.seek(0); buf.name = "clip.wav"; return buf

@override_settings(SER_ALLOW_DUMMY=True, SER_ARTIFACT_DIR="/nonexistent")
class ApiTests(TestCase):
    def setUp(self):
        reset_predictor(); self.c = APIClient(); self.h = {"HTTP_X_CLIENT_ID": "browser-1"}
    def test_health(self):
        r = self.c.get("/api/health/"); self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["model"]["dummy"])
    def test_predict_ok(self):
        r = self.c.post("/api/predict/", {"audio": make_wav()}, format="multipart", **self.h)
        self.assertEqual(r.status_code, 201, r.content)
        d = r.json(); self.assertIn(d["predicted"], ["Angry", "Happy", "Neutral", "Sad", "Surprise"])
        self.assertAlmostEqual(sum(d["probabilities"].values()), 1.0, places=2)
        self.assertFalse(d["has_audio"])
    def test_save_audio_only_with_consent(self):
        r = self.c.post("/api/predict/", {"audio": make_wav(), "save_audio": "true"}, format="multipart", **self.h)
        self.assertTrue(r.json()["has_audio"])
    def test_rejects_non_audio(self):
        f = io.BytesIO(b"this is not audio"); f.name = "x.wav"
        r = self.c.post("/api/predict/", {"audio": f}, format="multipart", **self.h)
        self.assertEqual(r.status_code, 400)
    def test_rejects_missing_file(self):
        self.assertEqual(self.c.post("/api/predict/", {}, format="multipart").status_code, 400)
    def test_rejects_too_short(self):
        r = self.c.post("/api/predict/", {"audio": make_wav(0.2)}, format="multipart", **self.h)
        self.assertEqual(r.status_code, 400)
    def test_rejects_silence(self):
        r = self.c.post("/api/predict/", {"audio": make_wav(2.0, amp=0.0)}, format="multipart", **self.h)
        self.assertEqual(r.status_code, 400)
    def test_history_is_scoped_per_client(self):
        self.c.post("/api/predict/", {"audio": make_wav()}, format="multipart", **self.h)
        self.assertEqual(self.c.get("/api/predictions/", **self.h).json()["count"], 1)
        self.assertEqual(self.c.get("/api/predictions/", HTTP_X_CLIENT_ID="someone-else").json()["count"], 0)
        self.assertEqual(self.c.get("/api/predictions/").json()["count"], 0)
    def test_feedback_flow(self):
        pid = self.c.post("/api/predict/", {"audio": make_wav()}, format="multipart", **self.h).json()["id"]
        r = self.c.post(f"/api/predictions/{pid}/feedback/", {"label": "Sad"}, format="json", **self.h)
        self.assertEqual(r.status_code, 200); self.assertEqual(r.json()["user_label"], "Sad")
        r = self.c.post(f"/api/predictions/{pid}/feedback/", {"label": "Sad"}, format="json", HTTP_X_CLIENT_ID="other")
        self.assertEqual(r.status_code, 404)
        r = self.c.post(f"/api/predictions/{pid}/feedback/", {"label": "Bored"}, format="json", **self.h)
        self.assertEqual(r.status_code, 400)

class AudioTests(TestCase):
    def test_rms_normalisation_matches_training(self):
        y = np.frombuffer(b"".join([make_wav(2.0, amp=0.05).getvalue()[44:]]), dtype="<i2").astype(np.float32) / 32768
        out = A.preprocess(y, {"highpass_hz": 60, "trim_top_db": 35, "loudness": {"method": "rms", "target": 0.06}})
        self.assertAlmostEqual(float(np.sqrt(np.mean(out ** 2))), 0.06, delta=0.01)


class NotebookParityTests(TestCase):
    """The serving preprocessing must equal the training notebook (capc1 cell 5). Reference copied verbatim."""
    def _ref(self, y):
        import pyloudnorm
        _meter = pyloudnorm.Meter(16000); lufs_target = -23.0
        try:
            if _meter is not None and len(y) >= int(0.4 * 16000):
                lufs = _meter.integrated_loudness(y.astype(np.float64))
                if np.isfinite(lufs):
                    y = y * (10.0 ** ((lufs_target - lufs) / 20.0))
            else:
                raise RuntimeError
        except Exception:
            rms = np.sqrt(np.mean(y ** 2)) + 1e-9
            y = y * (0.06 / rms)
        peak = np.max(np.abs(y)) + 1e-9
        if peak > 0.985:
            y = y * (0.985 / peak)
        return y.astype(np.float32)
    def test_lufs_matches_notebook(self):
        import scipy.signal, librosa
        rng = np.random.default_rng(0)
        for amp in (0.02, 0.2, 0.9):
            y = (amp * rng.standard_normal(32000)).astype(np.float32)
            ours = A.preprocess(y, {"highpass_hz": 60, "trim_top_db": 35, "loudness": {"method": "lufs", "target": -23.0}})
            sos = scipy.signal.butter(2, 60, btype="highpass", fs=16000, output="sos")
            ref = scipy.signal.sosfilt(sos, y).astype(np.float32)
            ref, _ = librosa.effects.trim(ref, top_db=35); ref = self._ref(ref)
            self.assertEqual(ours.shape, ref.shape); self.assertLess(float(np.abs(ours - ref).max()), 1e-5)


class EgemapsParityTests(TestCase):
    def test_process_signal_equals_process_file(self):
        import tempfile, os, opensmile, soundfile as sf
        from .services.predictor import egemaps_vector
        rng = np.random.default_rng(1)
        y = (0.1 * rng.standard_normal(48000)).astype(np.float32)
        smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.wav"); sf.write(p, y, 16000, subtype="FLOAT")
            ref = np.nan_to_num(smile.process_file(p).iloc[0].values.astype(np.float32))
        got = egemaps_vector(smile, y)
        self.assertEqual(got.shape, (88,)); self.assertLess(float(np.abs(got - ref).max()), 1e-3)


class EnsembleTests(TestCase):
    def test_blend_matches_notebook_formula(self):
        from .services.predictor import blend
        a = np.array([0.7, 0.1, 0.1, 0.05, 0.05]); b = np.array([0.1, 0.6, 0.1, 0.1, 0.1])
        out = blend(a, b, 0.35)
        np.testing.assert_allclose(out, 0.35 * a + 0.65 * b, atol=1e-9); self.assertAlmostEqual(out.sum(), 1.0)
    def test_classical_head_loads_notebook_style_pipeline(self):
        import tempfile, joblib, os
        from pathlib import Path
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from .services.predictor import ClassicalHead
        rng = np.random.default_rng(0)
        X = rng.standard_normal((100, 88)); y = np.arange(100) % 5
        pipe = Pipeline([("sc", StandardScaler()), ("svc", SVC(C=10, probability=True, random_state=0))]).fit(X, y)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "classical_model.joblib"; joblib.dump(pipe, p)
            head = ClassicalHead(p, 5)
            pr = head.proba((0.1 * rng.standard_normal(32000)).astype(np.float32))
        self.assertEqual(pr.shape, (5,)); self.assertAlmostEqual(float(pr.sum()), 1.0, places=5)

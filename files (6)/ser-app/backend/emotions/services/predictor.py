"""Model serving. One predictor per process, loaded lazily and kept in memory.
To change the model you only change what is in artifacts/ (see README) — no code change."""
import hashlib, json, logging, threading
from pathlib import Path
import numpy as np
from django.conf import settings
from ..models import EMOTIONS

log = logging.getLogger(__name__)
_lock = threading.Lock()
_predictor = None


class ModelNotReady(RuntimeError):
    pass


class DummyPredictor:
    """Placeholder so UI / API / DB work can proceed before the real model is exported.
    Output is pseudo-random but deterministic per audio. NEVER use in production."""
    is_dummy = True
    classes = EMOTIONS
    version = "DUMMY-not-a-real-model"
    preprocess_cfg = {"highpass_hz": 60, "trim_top_db": 35, "loudness": {"method": "rms", "target": 0.06}}
    def info(self): return {"version": self.version, "dummy": True, "classes": self.classes}
    def predict(self, y):
        seed = int(hashlib.md5(y.tobytes()).hexdigest()[:8], 16)
        z = np.random.default_rng(seed).normal(size=len(self.classes)) * 1.5
        e = np.exp(z - z.max()); return e / e.sum()


class FrozenLRPredictor:
    """Frozen SSL backbone (mean of hidden layers l0..l1) -> StandardScaler+LogReg (sklearn pipeline)."""
    is_dummy = False
    def __init__(self, art_dir: Path, manifest: dict):
        import joblib, torch
        from transformers import AutoModel
        self.torch = torch
        self.m = manifest
        self.classes = manifest["classes"]
        self.version = manifest["version"]
        self.preprocess_cfg = manifest["preprocess"]
        self.max_samples = int(manifest.get("max_seconds", 10) * 16_000)
        self.layers = manifest["layers"]            # [3, 10] -> hidden_states[3:10]
        self.norm_in = bool(manifest.get("norm_in", False))
        torch.set_num_threads(max(1, int(manifest.get("torch_threads", 2))))
        self.backbone = AutoModel.from_pretrained(str(art_dir / "backbone"), output_hidden_states=True).eval()
        self.clf = joblib.load(art_dir / "classifier.joblib")
        self.predict(np.zeros(16_000, dtype=np.float32) + 1e-3)      # warm-up
        log.info("Loaded model %s", self.version)
    def info(self): return {"version": self.version, "dummy": False, "classes": self.classes,
                            "backbone": self.m.get("backbone_name"), "trained_on": self.m.get("trained_on"),
                            "cv_accuracy": self.m.get("cv_accuracy")}
    def predict(self, y):
        torch = self.torch
        y = y[: self.max_samples]
        if self.norm_in: y = (y - y.mean()) / (y.std() + 1e-7)
        with torch.inference_mode():
            hs = self.backbone(input_values=torch.from_numpy(y)[None]).hidden_states
            l0, l1 = self.layers
            emb = torch.stack([h[0].float().mean(0) for h in hs[l0:l1]]).mean(0).numpy()
        return self.clf.predict_proba(emb[None])[0]



def blend(p_ssl: np.ndarray, p_clf: np.ndarray, w_ssl: float) -> np.ndarray:
    """Notebook formula: ensemble = w * champion_probs + (1 - w) * classical_probs."""
    p = w_ssl * np.asarray(p_ssl) + (1.0 - w_ssl) * np.asarray(p_clf)
    return p / p.sum()


class ClassicalHead:
    """The notebook's CLASSICAL model: openSMILE eGeMAPSv02 functionals (raw, no speaker norm) -> sklearn Pipeline(StandardScaler, SVC)."""
    def __init__(self, path: Path, n_classes: int, sklearn_version=None):
        import joblib, opensmile, sklearn
        if sklearn_version and sklearn_version != sklearn.__version__:
            log.warning("classical_model.joblib was trained with scikit-learn %s, server has %s", sklearn_version, sklearn.__version__)
        self.clf = joblib.load(path)
        self.smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                     feature_level=opensmile.FeatureLevel.Functionals)
        self.n_classes = n_classes
    def proba(self, y: np.ndarray) -> np.ndarray:
        x = egemaps_vector(self.smile, y)[None]
        p = self.clf.predict_proba(x)[0]
        out = np.zeros(self.n_classes, dtype=np.float64)
        out[np.asarray(self.clf.classes_, dtype=int)] = p      # class ids 0..4 == manifest["classes"] order
        return out


def _build_net(cfg_dir: Path, n_classes: int):
    """Serving copy of the notebook's `SSLForSER` (wavlm/hubert/wav2vec2). Names MUST match the saved state_dict:
    backbone.* , layer_weights , pool.att.* , head.1.*   (loss_fn.* from training is dropped)."""
    import torch, torch.nn as nn
    from transformers import AutoConfig, AutoModel

    class Pool(nn.Module):
        def __init__(s, dim):
            super().__init__(); s.att = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
        def forward(s, h):
            w = torch.softmax(s.att(h).squeeze(-1), dim=1).unsqueeze(-1)
            mean = (w * h).sum(1); var = (w * (h - mean.unsqueeze(1)) ** 2).sum(1)
            return torch.cat([mean, torch.sqrt(var.clamp_min(1e-6))], dim=-1)

    class Net(nn.Module):
        def __init__(s, cfg):
            super().__init__()
            s.backbone = AutoModel.from_config(cfg)
            s.backbone.eval()
            with torch.no_grad():
                n_states = len(s.backbone(input_values=torch.zeros(1, 16000)).hidden_states)
            s.layer_weights = nn.Parameter(torch.zeros(n_states))
            s.pool = Pool(cfg.hidden_size)
            s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * cfg.hidden_size, n_classes))
        def forward(s, wav):
            hs = torch.stack(s.backbone(input_values=wav).hidden_states, dim=0)
            w = torch.softmax(s.layer_weights, dim=0).view(-1, 1, 1, 1)
            return s.head(s.pool((w * hs).sum(0)))

    cfg = AutoConfig.from_pretrained(str(cfg_dir))
    cfg.output_hidden_states = True; cfg.layerdrop = 0.0
    return Net(cfg)


class FinetunedSSLPredictor:
    """Your champion: fine-tuned SSL encoder (WavLM-base-plus) + attentive-stats pooling + linear head.
    Loads weights from artifacts/model_state.pt, config from artifacts/backbone_config/ (no internet needed)."""
    is_dummy = False
    def __init__(self, art_dir: Path, manifest: dict):
        import torch
        self.torch = torch
        self.m = manifest
        self.classes = manifest["classes"]
        self.version = manifest["version"]
        self.preprocess_cfg = manifest["preprocess"]
        self.temperature = float(manifest.get("temperature", 1.0))
        self.max_samples = int(manifest.get("max_seconds", 10) * 16_000)
        torch.set_num_threads(max(1, int(manifest.get("torch_threads", 2))))
        self.net = _build_net(art_dir / "backbone_config", len(self.classes))
        sd = torch.load(art_dir / "model_state.pt", map_location="cpu")
        sd = {k: v for k, v in sd.items() if not k.startswith("loss_fn.")}
        res = self.net.load_state_dict(sd, strict=False)
        if res.missing_keys:
            raise RuntimeError(f"model_state.pt does not match the serving network, missing: {res.missing_keys[:5]}")
        if res.unexpected_keys:
            log.warning("ignored unexpected keys: %s", res.unexpected_keys[:5])
        self.net.eval()
        self.low_conf = manifest.get("low_confidence_threshold")
        # optional ensemble (champion + classical), exactly as in the notebook: w * SSL + (1-w) * classical
        ens = manifest.get("ensemble") or {}
        override = getattr(settings, "SER_USE_ENSEMBLE", "")
        want = ens.get("enabled", False) if override == "" else override == "1"
        self.w_ssl = float(ens.get("w_ssl", 1.0))
        self.classical = None
        cpath = art_dir / "classical_model.joblib"
        if want and cpath.exists():
            self.classical = ClassicalHead(cpath, len(self.classes), manifest.get("sklearn_version"))
        elif want:
            log.warning("ensemble requested but classical_model.joblib is missing -> champion only")
        self.predict(np.zeros(16_000, dtype=np.float32) + 1e-3)           # warm-up
        log.info("Loaded fine-tuned model %s (ensemble=%s)", self.version, self.classical is not None)
    def info(self):
        keys = ["backbone_name", "trained_on", "reported_test_accuracy", "reported_test_ci", "reported_val_accuracy",
                "reported_ensemble_accuracy", "evaluation_note", "expected_new_speaker_accuracy"]
        return {"version": self.version, "dummy": False, "classes": self.classes,
                "ensemble_active": self.classical is not None, **{k: self.m.get(k) for k in keys}}
    def predict(self, y):
        torch = self.torch
        y_c = y
        if len(y_c) > self.max_samples:                                   # centre crop, same as eval in training
            off = (len(y_c) - self.max_samples) // 2; y_c = y_c[off:off + self.max_samples]
        with torch.inference_mode():
            logits = self.net(torch.from_numpy(np.ascontiguousarray(y_c))[None]).float()[0] / self.temperature
            p_ssl = torch.softmax(logits, dim=0).numpy()
        if self.classical is not None:
            return blend(p_ssl, self.classical.proba(y), self.w_ssl)     # classical sees the FULL clip, like in the notebook
        return p_ssl



def _build_net_ac(cfg_dir: Path, n_classes: int, n_ac: int, ac_dim: int = 64):
    """Serving copy of the v5 notebook's `SER` (SSL encoder + attentive-stats pooling + eGeMAPS branch + MLP head).
    Parameter names MUST match the training model: bb.* , lw , pool.att.* , ac.1.* , head.1.* , head.4.*"""
    import torch, torch.nn as nn
    from transformers import AutoConfig, AutoModel

    class Pool(nn.Module):
        def __init__(s, dim):
            super().__init__(); s.att = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
        def forward(s, h):
            w = torch.softmax(s.att(h).squeeze(-1), dim=1).unsqueeze(-1)
            mean = (w * h).sum(1); var = (w * (h - mean.unsqueeze(1)) ** 2).sum(1)
            return torch.cat([mean, torch.sqrt(var.clamp_min(1e-6))], dim=-1)

    class Net(nn.Module):
        def __init__(s, cfg):
            super().__init__()
            s.bb = AutoModel.from_config(cfg); s.bb.eval()
            with torch.no_grad():
                n_states = len(s.bb(input_values=torch.zeros(1, 16000)).hidden_states)
            s.lw = nn.Parameter(torch.zeros(n_states)); H = cfg.hidden_size
            s.pool = Pool(H)
            s.ac = nn.Sequential(nn.Dropout(0.3), nn.Linear(n_ac, ac_dim), nn.GELU())
            s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * H + ac_dim, 256), nn.GELU(), nn.Dropout(0.2),
                                   nn.Linear(256, n_classes))
        def forward(s, wav, feats):
            hs = torch.stack(s.bb(input_values=wav).hidden_states, dim=0)
            h = (torch.softmax(s.lw, dim=0).view(-1, 1, 1, 1) * hs).sum(0).float()
            return s.head(torch.cat([s.pool(h), s.ac(feats)], dim=-1))

    cfg = AutoConfig.from_pretrained(str(cfg_dir))
    cfg.output_hidden_states = True; cfg.layerdrop = 0.0
    return Net(cfg)


def egemaps_vector(smile, y: np.ndarray) -> np.ndarray:
    """88-d eGeMAPSv02 functionals of the already-preprocessed 16 kHz signal (same as training: process on the processed audio)."""
    return np.nan_to_num(smile.process_signal(y, 16_000).iloc[0].values.astype(np.float32))


class FinetunedSSLACPredictor:
    """v5 app-mode champion: fine-tuned WavLM + eGeMAPS branch (global z-score, NO speaker statistics)."""
    is_dummy = False
    def __init__(self, art_dir: Path, manifest: dict):
        import torch, opensmile
        self.torch = torch
        self.m = manifest
        self.classes = manifest["classes"]; self.version = manifest["version"]
        self.preprocess_cfg = manifest["preprocess"]
        self.temperature = float(manifest.get("temperature", 1.0))
        self.low_conf = manifest.get("low_confidence_threshold")
        self.max_samples = int(manifest.get("max_seconds", 10) * 16_000)
        torch.set_num_threads(max(1, int(manifest.get("torch_threads", 2))))
        st = np.load(art_dir / "ac_stats.npz"); self.ac_mean, self.ac_std = st["mean"], st["std"]
        self.smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                     feature_level=opensmile.FeatureLevel.Functionals)
        self.net = _build_net_ac(art_dir / "backbone_config", len(self.classes), len(self.ac_mean),
                                 int(manifest.get("ac_dim", 64)))
        sd = torch.load(art_dir / "model_state.pt", map_location="cpu")
        sd = {k: v for k, v in sd.items() if not k.startswith("loss.")}
        res = self.net.load_state_dict(sd, strict=False)
        if res.missing_keys:
            raise RuntimeError(f"model_state.pt does not match the serving network, missing: {res.missing_keys[:5]}")
        if res.unexpected_keys:
            log.warning("ignored unexpected keys: %s", res.unexpected_keys[:5])
        self.net.eval()
        self.predict((np.random.default_rng(0).standard_normal(32_000) * 0.05).astype(np.float32))   # warm-up
        log.info("Loaded model %s", self.version)
    def info(self):
        keys = ["backbone_name", "trained_on", "cv_accuracy", "cv_ci", "evaluation_note", "temperature"]
        return {"version": self.version, "dummy": False, "classes": self.classes, **{k: self.m.get(k) for k in keys}}
    def acoustic(self, y):
        a = egemaps_vector(self.smile, y)
        return np.clip((a - self.ac_mean) / (self.ac_std + 1e-6), -5, 5).astype(np.float32)
    def predict(self, y):
        torch = self.torch
        feats = self.acoustic(y)                                          # full clip, like training
        w = y
        if len(w) > self.max_samples:                                     # centre crop for the encoder, like eval in training
            off = (len(w) - self.max_samples) // 2; w = w[off:off + self.max_samples]
        with torch.inference_mode():
            logits = self.net(torch.from_numpy(np.ascontiguousarray(w))[None], torch.from_numpy(feats)[None]).float()[0]
            return torch.softmax(logits / self.temperature, dim=0).numpy()


def get_predictor():
    global _predictor
    if _predictor is not None:
        return _predictor
    with _lock:
        if _predictor is not None:
            return _predictor
        art = Path(settings.SER_ARTIFACT_DIR)
        mf = art / "manifest.json"
        if mf.exists():
            manifest = json.loads(mf.read_text())
            kind = {"frozen_lr": FrozenLRPredictor, "finetuned_ssl": FinetunedSSLPredictor,
                     "finetuned_ssl_ac": FinetunedSSLACPredictor}[manifest.get("type", "frozen_lr")]
            _predictor = kind(art, manifest)
        elif settings.SER_ALLOW_DUMMY:
            log.warning("No exported model in %s -> serving the DUMMY model", art)
            _predictor = DummyPredictor()
        else:
            raise ModelNotReady(f"No model found in {art}. Export one (see README) or set SER_ALLOW_DUMMY=1 for dev.")
        return _predictor


def reset_predictor():       # used by tests
    global _predictor
    _predictor = None

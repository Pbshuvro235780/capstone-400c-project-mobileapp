"""Audio decoding + preprocessing. MUST mirror the training notebook (v5 app-mode):
16 kHz mono -> 60 Hz high-pass -> edge trim (top_db 35) -> per-utterance loudness -> clip.
All numbers come from artifacts/manifest.json so training and serving cannot drift apart."""
import os, subprocess, tempfile
import numpy as np
import scipy.signal

SR = 16_000

class AudioError(ValueError):
    """Raised for user-fixable problems (bad file, too short, silent...). Maps to HTTP 400."""

def decode_to_mono16k(data: bytes) -> np.ndarray:
    # temp file (not a pipe): some containers (mp4/m4a) need seeking
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        f.write(data); path = f.name
    try:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
            capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise AudioError("Audio decoding timed out.")
    finally:
        os.unlink(path)
    if proc.returncode != 0 or not proc.stdout:
        raise AudioError("Could not decode this file as audio. Try wav, mp3, m4a, webm or ogg.")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


_meter = None
def _lufs_normalize(y: np.ndarray, target: float) -> np.ndarray:
    """Mirror of `loudness_normalize` in the training notebook (capc1): LUFS norm, RMS fallback, peak limiter."""
    global _meter
    try:
        import pyloudnorm as pyln
        if _meter is None:
            _meter = pyln.Meter(SR)
        if len(y) >= int(0.4 * SR):
            lufs = _meter.integrated_loudness(y.astype(np.float64))
            if np.isfinite(lufs):
                y = y * (10.0 ** ((target - lufs) / 20.0))
        else:
            raise RuntimeError
    except Exception:
        rms = np.sqrt(np.mean(y ** 2)) + 1e-9
        y = y * (0.06 / rms)
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 0.985:
        y = y * (0.985 / peak)
    return y.astype(np.float32)

def preprocess(y: np.ndarray, cfg: dict, min_seconds: float = 0.3) -> np.ndarray:
    import librosa
    if y.size == 0 or float(np.sqrt(np.mean(y ** 2))) < 1e-4:
        raise AudioError("The recording is silent. Please speak closer to the microphone.")
    sos = scipy.signal.butter(2, cfg.get("highpass_hz", 60), btype="highpass", fs=SR, output="sos")
    y = scipy.signal.sosfilt(sos, y).astype(np.float32)
    y, _ = librosa.effects.trim(y, top_db=cfg.get("trim_top_db", 35))
    if len(y) < int(min_seconds * SR):
        raise AudioError("Speech part is too short after removing silence.")
    loud = cfg.get("loudness", {"method": "rms", "target": 0.06})
    if loud["method"] == "rms":                      # v5 app-mode recipe
        y = y * (loud["target"] / (float(np.sqrt(np.mean(y ** 2))) + 1e-9))
        return np.clip(y, -1.0, 1.0).astype(np.float32)
    if loud["method"] == "lufs":                     # capc1 champion recipe (EBU R128, -23 LUFS)
        return _lufs_normalize(y, loud["target"])
    raise ValueError(f"unknown loudness method {loud['method']}")

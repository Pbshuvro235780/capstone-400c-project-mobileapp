# ======================================================================================
# PASTE AS THE LAST CELL of  capc1.ipynb  or  final-capstone.ipynb  (after CELL 16 "Save artifacts", same session).
# Exports EXACTLY what your notebook produced for the web app:
#   - the champion (fine-tuned WavLM-base-plus)  +  the classical SVM  +  your ensemble weight (w_ssl)
#   - the confidence temperature, the LUFS preprocessing numbers, your reported accuracies
# and runs a PARITY CHECK: the app's pipeline must give the same probabilities as your notebook.
# Output:  /kaggle/working/ser_artifacts  (+ .zip)   ->   unzip into   ser-app/artifacts/
# ======================================================================================
import json, shutil, sklearn
import torch, torch.nn as nn
from transformers import AutoConfig, AutoModel

name  = CHAMPION                                   # "microsoft/wavlm-base-plus"
short = name.split("/")[-1]
OUT   = "/kaggle/working/ser_artifacts" if os.path.isdir("/kaggle/working") else "./ser_artifacts"
os.makedirs(OUT, exist_ok=True)

# 1) champion weights (training-only loss weights dropped) + backbone config (server needs no internet)
torch.save({k: v.cpu() for k, v in STATES[name].items() if not k.startswith("loss_fn.")}, os.path.join(OUT, "model_state.pt"))
AutoConfig.from_pretrained(name).save_pretrained(os.path.join(OUT, "backbone_config"))

# 2) classical model: exported only if it is the sklearn SVM pipeline (LightGBM -> champion-only app)
HAS_CLASSICAL = hasattr(CLASSICAL, "named_steps")
ENSEMBLE_ON = bool(USE_ENSEMBLE) and HAS_CLASSICAL
if HAS_CLASSICAL:
    joblib.dump(CLASSICAL, os.path.join(OUT, "classical_model.joblib"))
else:
    print("classical model is", CLASSICAL_NAME, "-> NOT exported; the app will use the champion alone")

# 3) your reported numbers, straight from your own results file
fr = json.load(open(os.path.join(ART_DIR, "final_results.json")))
def acc_of(key):
    r = next((r for r in fr["test_table"] if key in str(r.get("model", ""))), {})
    return (float(r["accuracy"]), r.get("acc_ci")) if r else (None, None)
champ_acc, champ_ci = acc_of(short); ens_acc, ens_ci = acc_of("Ensemble")
manifest = dict(
    type="finetuned_ssl", version=f"{short}-finetuned-final-capstone", backbone_name=name, classes=EMOTIONS,
    temperature=float(TEMPS[name]), max_seconds=CFG["max_eval_sec"],
    preprocess=dict(highpass_hz=CFG["highpass_hz"], trim_top_db=CFG["trim_top_db"], loudness=dict(method="lufs", target=CFG["lufs_target"])),
    ensemble=dict(enabled=ENSEMBLE_ON, w_ssl=float(W_ENS), classical=CLASSICAL_NAME),
    sklearn_version=sklearn.__version__,
    trained_on="Bengali acted speech, speaker-disjoint split (57 speakers)",
    reported_test_accuracy=champ_acc, reported_test_ci=champ_ci, reported_ensemble_accuracy=ens_acc,
    reported_val_accuracy=float(RUNS[name]["val"]["acc"]),
    evaluation_note="Test = 4 unseen speakers (150 clips). K-fold validation macro-F1 = 0.685 +/- 0.037.",
    expected_new_speaker_accuracy="roughly 65-70% on new voices (K-fold level)",
)
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2, default=str)

# 4) PARITY CHECK ---------------------------------------------------------------------------------------
class Pool(nn.Module):
    def __init__(s, d): super().__init__(); s.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))
    def forward(s, h):
        w = torch.softmax(s.att(h).squeeze(-1), 1).unsqueeze(-1); m = (w * h).sum(1); v = (w * (h - m.unsqueeze(1)) ** 2).sum(1)
        return torch.cat([m, torch.sqrt(v.clamp_min(1e-6))], -1)
class ServingNet(nn.Module):                      # same code as backend/emotions/services/predictor.py
    def __init__(s, cfg, n):
        super().__init__(); s.backbone = AutoModel.from_config(cfg); s.backbone.eval()
        with torch.no_grad(): k = len(s.backbone(input_values=torch.zeros(1, 16000)).hidden_states)
        s.layer_weights = nn.Parameter(torch.zeros(k)); s.pool = Pool(cfg.hidden_size)
        s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * cfg.hidden_size, n))
    def forward(s, wav):
        hs = torch.stack(s.backbone(input_values=wav).hidden_states, 0)
        return s.head(s.pool((torch.softmax(s.layer_weights, 0).view(-1, 1, 1, 1) * hs).sum(0)))
cfg = AutoConfig.from_pretrained(os.path.join(OUT, "backbone_config")); cfg.output_hidden_states = True; cfg.layerdrop = 0.0
serve = ServingNet(cfg, len(EMOTIONS)).to(DEVICE)
r = serve.load_state_dict(torch.load(os.path.join(OUT, "model_state.pt"), map_location=DEVICE), strict=False)
assert not r.missing_keys, f"MISSING KEYS {r.missing_keys[:5]}"; serve.eval()
ref = SSLForSER(name, len(EMOTIONS), CFG["n_freeze_layers"]).to(DEVICE); ref.load_state_dict(STATES[name], strict=False); ref.eval()
smile_srv = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals) if ENSEMBLE_ON else None
sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
bad = 0
for i in range(min(8, len(TEST))):
    y_, _ = sf.read(TEST.proc_path.values[i], dtype="float32")
    w = torch.from_numpy(y_[: int(CFG["max_eval_sec"] * CFG["sr"])])[None].to(DEVICE); wm = torch.ones_like(w, dtype=torch.long)
    with torch.no_grad(): a = serve(w)[0].cpu().numpy(); b = ref(w, wm)[1][0].cpu().numpy()
    p_srv = sm(a / TEMPS[name]); p_ref = sm(b / TEMPS[name])
    if ENSEMBLE_ON:
        f_srv = np.nan_to_num(smile_srv.process_signal(y_, 16000).iloc[0].values.astype(np.float32))[None]
        p_srv = W_ENS * p_srv + (1 - W_ENS) * CLASSICAL.predict_proba(f_srv)[0]
        p_ref = W_ENS * p_ref + (1 - W_ENS) * CLASSICAL.predict_proba(Xte[i:i + 1])[0]
    bad += int(p_srv.argmax() != p_ref.argmax() or np.abs(p_srv - p_ref).max() > 1e-2)
print("PARITY:", "OK - the app gives the same probabilities as your notebook" if bad == 0 else f"MISMATCH on {bad} clips -> do NOT deploy")
shutil.make_archive(os.path.splitext(OUT)[0] if OUT.endswith(".zip") else OUT, "zip", OUT)
print(json.dumps(manifest, indent=2, default=str)); print("-> download", OUT + ".zip")

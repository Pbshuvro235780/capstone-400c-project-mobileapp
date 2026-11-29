# ======================================================================================
# PASTE AS THE LAST CELL of  capstone_app_v5.ipynb  (same session: needs OOFS, A, A_raw, man, SER, DS, ...).
# 1) calibrates confidence on the honest out-of-fold logits + prints coverage/accuracy table
# 2) trains the FINAL model (v5 recipe, WavLM) on ALL 57 speakers  (~20-25 min on a T4)
# 3) exports it for the web app and runs a PARITY CHECK (serving net == trained net)
# Output: /kaggle/working/ser_artifacts(.zip)  ->  unzip into  ser-app/artifacts/
# ======================================================================================
import json, shutil
from scipy.special import log_softmax, softmax
from scipy.optimize import minimize_scalar
import torch, torch.nn as nn
from transformers import AutoConfig, AutoModel

KEY, SEED = "wavlm-base-plus", 42
OUT = os.path.join(WORK, "ser_artifacts"); os.makedirs(OUT, exist_ok=True)
N = len(man)

# ---------- 1) calibration + confidence table from OUT-OF-FOLD logits (57 speakers, honest) ----------
L = OOFS[(KEY, SEED)]
T = float(minimize_scalar(lambda t: -log_softmax(L / t, axis=1)[np.arange(N), y_all].mean(), bounds=(0.3, 5.0), method="bounded").x)
P = softmax(L / T, axis=1); conf, pred = P.max(1), P.argmax(1)
print(f"temperature T = {T:.3f}   OOF acc = {(pred == y_all).mean():.4f}   top-2 acc = {(np.argsort(-P, 1)[:, :2] == y_all[:, None]).any(1).mean():.4f}")
rows = []
for t in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    m_ = conf >= t; rows.append((t, m_.mean(), (pred[m_] == y_all[m_]).mean() if m_.any() else float("nan")))
    print(f"  confidence >= {t:.1f}: answers {m_.mean():5.0%} of clips, accuracy on those {rows[-1][2]:.3f}")
THRESH = next((t for t, cov, a in rows if a >= 0.75 and cov >= 0.5), 0.5)       # change if you prefer another trade-off
print("low-confidence threshold used by the app:", THRESH)

# ---------- 2) train the FINAL model on ALL clips (identical recipe to the validated folds) ----------
mc = MODEL_CFG[KEY]; n_ep = mc["epochs"]; ga = CFG["grad_accum"]
set_seed(SEED)
tr = DataLoader(DS(np.arange(N), True), batch_size=CFG["batch_size"], shuffle=True, drop_last=True,
                collate_fn=collate, num_workers=2, pin_memory=DEVICE == "cuda")
model = SER(KEY).to(DEVICE); opt = make_opt(model)
total = max(1, len(tr) // ga) * n_ep
sch = get_cosine_schedule_with_warmup(opt, int(CFG["warmup_frac"] * total), total)
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda"); params = [p for p in model.parameters() if p.requires_grad]
swa, n_swa, t0 = None, 0, time.time()
for ep in range(1, n_ep + 1):
    model.train(); tl = nb = 0; opt.zero_grad(set_to_none=True)
    for st, (w, wm, f, y) in enumerate(tr):
        w, wm, f, y = w.to(DEVICE), wm.to(DEVICE), f.to(DEVICE), y.to(DEVICE)
        with torch.autocast("cuda", enabled=DEVICE == "cuda"): loss, _ = model(w, wm, f, y); l = loss / ga
        scaler.scale(l).backward()
        if (st + 1) % ga == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, CFG["grad_clip"])
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
        tl += loss.item(); nb += 1
    if ep > n_ep - CFG["swa_last"]:
        sd = model.state_dict()
        if swa is None: swa = {k: (v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()) for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if v.is_floating_point(): swa[k] += v.detach().float().cpu()
        n_swa += 1
    print(f"FINAL model ep{ep:02d}/{n_ep} loss {tl / nb:.4f} | {(time.time() - t0) / 60:.1f} min")
sd = model.state_dict()
model.load_state_dict({k: ((swa[k] / n_swa).to(sd[k].dtype) if sd[k].is_floating_point() else swa[k]) for k in sd})
model.eval()

# ---------- 3) export ----------
state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("loss.")}
torch.save(state, os.path.join(OUT, "model_state.pt"))
AutoConfig.from_pretrained(mc["name"]).save_pretrained(os.path.join(OUT, "backbone_config"))
np.savez(os.path.join(OUT, "ac_stats.npz"), mean=A_raw.mean(0).astype(np.float32), std=A_raw.std(0).astype(np.float32))
cv_acc = float((np.mean([softmax(OOFS[(KEY, s)], 1) for s in mc["seeds"]], 0).argmax(1) == y_all).mean())
manifest = dict(
    type="finetuned_ssl_ac", version=f"{KEY}-finetuned-v5-appmode", backbone_name=mc["name"], classes=EMOTIONS,
    temperature=T, low_confidence_threshold=THRESH, max_seconds=CFG["max_eval_sec"], ac_dim=CFG["ac_dim"],
    preprocess=dict(highpass_hz=CFG["highpass_hz"], trim_top_db=CFG["trim_top_db"], loudness=dict(method="rms", target=0.06)),
    trained_on=f"{N} clips, {man.speaker.nunique()} speakers (Bengali acted speech)",
    cv_accuracy=cv_acc, cv_ci=[0.647, 0.719],
    evaluation_note="Speaker-independent 5-fold CV (57 speakers, single clip, no speaker statistics). Real microphones may be harder.",
)
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)

# ---------- PARITY CHECK: serving net (same code as backend predictor.py) vs the model just trained ----------
class Pool(nn.Module):
    def __init__(s, d): super().__init__(); s.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))
    def forward(s, h):
        w = torch.softmax(s.att(h).squeeze(-1), 1).unsqueeze(-1); m = (w * h).sum(1); v = (w * (h - m.unsqueeze(1)) ** 2).sum(1)
        return torch.cat([m, torch.sqrt(v.clamp_min(1e-6))], -1)
class ServingNet(nn.Module):
    def __init__(s, cfg, n_ac, n=5, ac_dim=64):
        super().__init__(); s.bb = AutoModel.from_config(cfg); s.bb.eval()
        with torch.no_grad(): k = len(s.bb(input_values=torch.zeros(1, 16000)).hidden_states)
        s.lw = nn.Parameter(torch.zeros(k)); H = cfg.hidden_size; s.pool = Pool(H)
        s.ac = nn.Sequential(nn.Dropout(0.3), nn.Linear(n_ac, ac_dim), nn.GELU())
        s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * H + ac_dim, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, n))
    def forward(s, w, f):
        hs = torch.stack(s.bb(input_values=w).hidden_states, 0)
        h = (torch.softmax(s.lw, 0).view(-1, 1, 1, 1) * hs).sum(0).float()
        return s.head(torch.cat([s.pool(h), s.ac(f)], -1))
cfg = AutoConfig.from_pretrained(os.path.join(OUT, "backbone_config")); cfg.output_hidden_states = True; cfg.layerdrop = 0.0
serve = ServingNet(cfg, A.shape[1]).to(DEVICE)
r = serve.load_state_dict(torch.load(os.path.join(OUT, "model_state.pt"), map_location=DEVICE), strict=False)
assert not r.missing_keys, f"MISSING KEYS {r.missing_keys[:5]}"; serve.eval()
bad = 0
for i in np.linspace(0, N - 1, 8).astype(int):
    y_, _ = sf.read(man.proc_path[i], dtype="float32"); y_ = y_[: int(CFG["max_eval_sec"] * CFG["sr"])]
    w = torch.from_numpy(y_)[None].to(DEVICE); wm = torch.ones_like(w, dtype=torch.long); f = torch.from_numpy(A[i])[None].to(DEVICE)
    with torch.no_grad(): a = serve(w, f); b = model(w, wm, f)[1]
    bad += int(a.argmax(1).item() != b.argmax(1).item() or (a - b).abs().max().item() > 1e-2)
    feat_srv = np.clip((np.nan_to_num(smile.process_signal(sf.read(man.proc_path[i], dtype="float32")[0], 16000).iloc[0].values.astype(np.float32)) - A_raw.mean(0)) / (A_raw.std(0) + 1e-6), -5, 5)
    bad += int(np.abs(feat_srv - A[i]).max() > 1e-2)
print("PARITY:", "OK - serving network and eGeMAPS features == trained model" if bad == 0 else f"MISMATCH ({bad}) -> do NOT deploy")
shutil.make_archive(os.path.join(WORK, "ser_artifacts"), "zip", OUT)
print(json.dumps(manifest, indent=2)); print("-> download", os.path.join(WORK, "ser_artifacts.zip"))

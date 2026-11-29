"""
NO GPU, NO re-training. Builds the web-app artifacts from the files your capc1 notebook ALREADY saved
(CELL 16 "Save artifacts"):  <ART_DIR>/ssl_wavlm-base-plus/model_state.pt  +  model_card.json  (+ final_results.json)

Usage (CPU is enough; Kaggle CPU session or your own PC with internet for the small config download):
    python export_from_saved_files.py  /path/to/artifacts  /path/to/ser_artifacts
where /path/to/artifacts is the folder that contains  ssl_wavlm-base-plus/  (downloaded from your Kaggle notebook Output).
Needs:  pip install torch transformers
"""
import json, os, sys, glob, shutil
import torch, torch.nn as nn
from transformers import AutoConfig, AutoModel

src = sys.argv[1] if len(sys.argv) > 1 else "."
out = sys.argv[2] if len(sys.argv) > 2 else "./ser_artifacts"
os.makedirs(out, exist_ok=True)

# ---- find the champion folder (model_card.json says champion=true) ----
cards = glob.glob(os.path.join(src, "**", "model_card.json"), recursive=True)
assert cards, f"no model_card.json found under {src}"
champ = None
for c in cards:
    card = json.load(open(c))
    if card.get("champion"):
        champ = (os.path.dirname(c), card)
assert champ, "no model_card.json with champion=true"
d, card = champ
name = card["model_name"]; classes = card["emotions"]; temp = float(card["temperature"])
print("champion:", name, "| temperature", temp, "| folder", d)

# ---- weights + config ----
state = {k: v.cpu() for k, v in torch.load(os.path.join(d, "model_state.pt"), map_location="cpu").items() if not k.startswith("loss_fn.")}
torch.save(state, os.path.join(out, "model_state.pt"))
cfg = AutoConfig.from_pretrained(name); cfg.save_pretrained(os.path.join(out, "backbone_config"))

# ---- preprocessing numbers + reported accuracy from final_results.json (if present) ----
fr_path = next(iter(glob.glob(os.path.join(src, "**", "final_results.json"), recursive=True)), None)
fr = json.load(open(fr_path)) if fr_path else {}
conf = fr.get("config", {})
short = name.split("/")[-1]
row = next((r for r in fr.get("test_table", []) if short in str(r.get("model", ""))), {})
manifest = dict(
    type="finetuned_ssl", version=f"{short}-finetuned-capc1", backbone_name=name, classes=classes, temperature=temp,
    max_seconds=conf.get("max_eval_sec", 10.0),
    preprocess=dict(highpass_hz=conf.get("highpass_hz", 60), trim_top_db=conf.get("trim_top_db", 35),
                    loudness=dict(method="lufs", target=conf.get("lufs_target", -23.0))),
    ensemble=dict(enabled=False),                     # capc1: champion alone was better than the ensemble
    trained_on="Bengali acted speech, speaker-disjoint split (57 speakers)",
    reported_test_accuracy=row.get("accuracy"), reported_test_ci=row.get("acc_ci"), reported_val_accuracy=card.get("val_macro_f1"),
    evaluation_note="Test = 4 unseen speakers (180 clips).",
    expected_new_speaker_accuracy="roughly 65-70% on new voices (K-fold level)",
)
json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=2, default=str)

# ---- self-check: weights must fit the serving network (same code as backend/.../predictor.py) ----
class Pool(nn.Module):
    def __init__(s, dim): super().__init__(); s.att = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
    def forward(s, h):
        w = torch.softmax(s.att(h).squeeze(-1), 1).unsqueeze(-1); m = (w * h).sum(1); v = (w * (h - m.unsqueeze(1)) ** 2).sum(1)
        return torch.cat([m, torch.sqrt(v.clamp_min(1e-6))], -1)
class Net(nn.Module):
    def __init__(s, cfg, n):
        super().__init__(); s.backbone = AutoModel.from_config(cfg); s.backbone.eval()
        with torch.no_grad(): k = len(s.backbone(input_values=torch.zeros(1, 16000)).hidden_states)
        s.layer_weights = nn.Parameter(torch.zeros(k)); s.pool = Pool(cfg.hidden_size)
        s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * cfg.hidden_size, n))
    def forward(s, wav):
        hs = torch.stack(s.backbone(input_values=wav).hidden_states, 0)
        return s.head(s.pool((torch.softmax(s.layer_weights, 0).view(-1, 1, 1, 1) * hs).sum(0)))
cfg.output_hidden_states = True; cfg.layerdrop = 0.0
net = Net(cfg, len(classes)); res = net.load_state_dict(state, strict=False); net.eval()
assert not res.missing_keys, f"MISSING KEYS: {res.missing_keys[:5]}  -> do NOT deploy"
with torch.no_grad(): p = torch.softmax(net(torch.randn(1, 32000) * 0.05)[0] / temp, 0)
assert torch.isfinite(p).all() and abs(float(p.sum()) - 1) < 1e-4
print("SELF-CHECK OK: weights fit the serving network (unexpected keys ignored:", len(res.unexpected_keys), ")")
shutil.make_archive(out, "zip", out); print("done ->", out, "and", out + ".zip")

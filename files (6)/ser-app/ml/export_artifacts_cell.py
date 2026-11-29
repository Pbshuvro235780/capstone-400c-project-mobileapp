# ============================================================
# Paste as the LAST cell of  capstone_app_v5.ipynb  (after the frozen-feature cell, so
# ART/emb_wavlm-base-plus_frozen.npy exists). It trains the final classifier on ALL clips and writes
# everything the web app needs into  /kaggle/working/ser_artifacts/ .
# Then download that folder and put its CONTENTS into  ser-app/artifacts/ .
# ============================================================
import json, joblib, shutil
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel

KEY = "wavlm-base-plus"
OUT = os.path.join(WORK, "ser_artifacts"); os.makedirs(OUT, exist_ok=True)
X = np.load(os.path.join(ART, f"emb_{KEY}_frozen.npy"))              # raw frozen embeddings, app-mode (no speaker norm)
clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)).fit(X, y_all)
joblib.dump(clf, os.path.join(OUT, "classifier.joblib"))
AutoModel.from_pretrained(MODEL_CFG[KEY]["name"]).save_pretrained(os.path.join(OUT, "backbone"))   # baked in: no internet needed at runtime

# honest accuracy of THIS recipe = the OOF number printed by the frozen cell for this backbone
cv_acc = float(accuracy_score(y_all, PF[KEY].argmax(1))) if "PF" in globals() and KEY in PF else None
manifest = dict(
    version=f"{KEY}-frozen-lr-v1", backbone_name=MODEL_CFG[KEY]["name"], classes=EMOTIONS,
    layers=[3, 10], norm_in=MODEL_CFG[KEY]["norm_in"], max_seconds=CFG["max_eval_sec"],
    preprocess=dict(highpass_hz=CFG["highpass_hz"], trim_top_db=CFG["trim_top_db"],
                    loudness=dict(method="rms", target=0.06)),       # v5 uses gain = 0.06 / rms  (per utterance)
    trained_on=f"{len(man)} clips, {man.speaker.nunique()} speakers (Bengali acted speech)",
    cv_accuracy=cv_acc, cv_note="speaker-grouped 5-fold OOF accuracy (notun speaker-er upor)",
)
json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
shutil.make_archive(os.path.join(WORK, "ser_artifacts"), "zip", OUT)
print(json.dumps(manifest, indent=2)); print("-> download", os.path.join(WORK, "ser_artifacts.zip"))

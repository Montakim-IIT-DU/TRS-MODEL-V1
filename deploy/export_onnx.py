"""
Export TRS trained models to ONNX for Triton Inference Server.

Run ONCE after training completes:
    python deploy/export_onnx.py

What this produces in deploy/model_repository/trs_scoring/1/:
    xgboost.onnx            — XGBClassifier → ONNX (41 float32 → proba[batch,2])
    autoencoder.onnx        — PyTorch AE    → ONNX (41 float32 → recon[batch,41])
    ensemble_weights.pkl/.json — calibrated weights dict {xgb, ae, rules}
    meta.pkl/.json          — {xgb_threshold, ae_threshold, feature_names,
                                critical_override_score}
    export_info.json        — {xgb_output_mode, n_features}

Both onnx_server.py and the Triton python backend (model.py) load the .json
forms directly (no joblib/pickle dependency needed at serving time) — the
.pkl forms are kept only for non-Triton consumers.
"""
import sys
import json
import shutil
import yaml
import numpy as np
import joblib
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "deploy" / "model_repository" / "trs_scoring" / "1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CFG_PATH = ROOT / "config.yaml"
with open(CFG_PATH) as f:
    cfg = yaml.safe_load(f)

MODELS_DIR = ROOT / cfg["paths"]["models_dir"]

# ─────────────────────────────────────────────────────────────────
# 1. Load trained artefacts
# ─────────────────────────────────────────────────────────────────
print("Loading trained artefacts...")

xgb_data = joblib.load(MODELS_DIR / "xgboost_model.pkl")
xgb_clf   = xgb_data["model"]          # XGBClassifier
xgb_thr   = xgb_data["threshold"]
feat_names = xgb_data["feature_names"]  # list[str] len=41
N_FEAT = len(feat_names)
assert N_FEAT == 41, f"Expected 41 features, got {N_FEAT}"

ae_ckpt = torch.load(MODELS_DIR / "autoencoder.pt", map_location="cpu")
ae_cfg  = ae_ckpt["ae_cfg"]
ae_thr  = ae_ckpt["anomaly_threshold"]

from src.models.autoencoder import _Autoencoder
ae_model = _Autoencoder(
    input_dim=ae_cfg["architecture"][0],
    enc_dims=ae_cfg["architecture"][1:],
    dropout=ae_cfg["dropout"],
)
ae_model.load_state_dict(ae_ckpt["state_dict"])
ae_model.eval()

ensemble_weights = joblib.load(MODELS_DIR / "ensemble_weights.pkl")

print(f"  XGBoost threshold : {xgb_thr:.4f}")
print(f"  AE threshold      : {ae_thr:.6f}")
print(f"  Ensemble weights  : {ensemble_weights}")

# ─────────────────────────────────────────────────────────────────
# 2. Export XGBoost -> ONNX  (XGBoost 3.x native export)
# ─────────────────────────────────────────────────────────────────
print("\nExporting XGBoost -> ONNX...")
xgb_onnx_path = OUT_DIR / "xgboost.onnx"

try:
    # Preferred: onnxmltools with skl2onnx (registers XGBoost converter)
    from onnxmltools.convert import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType as OFT
    initial_type = [("float_input", OFT([None, N_FEAT]))]
    xgb_proto = convert_xgboost(xgb_clf, initial_types=initial_type)
    with open(xgb_onnx_path, "wb") as f:
        f.write(xgb_proto.SerializeToString())
    xgb_export_method = "onnxmltools"
except Exception as e1:
    # Fallback: XGBoost native save_model (>= 1.7, outputs raw scores)
    print(f"  onnxmltools path failed ({e1}), trying XGBoost native...")
    xgb_clf.save_model(str(xgb_onnx_path))
    xgb_export_method = "native"

print(f"  Saved ({xgb_export_method}): {xgb_onnx_path}")

# ─────────────────────────────────────────────────────────────────
# 3. Export Autoencoder → ONNX
# ─────────────────────────────────────────────────────────────────
print("\nExporting Autoencoder -> ONNX...")
dummy = torch.zeros(1, N_FEAT, dtype=torch.float32)
ae_onnx_path = OUT_DIR / "autoencoder.onnx"
torch.onnx.export(
    ae_model,
    dummy,
    str(ae_onnx_path),
    input_names=["features"],
    output_names=["reconstructed"],
    dynamic_axes={
        "features":     {0: "batch_size"},
        "reconstructed": {0: "batch_size"},
    },
    opset_version=17,
    do_constant_folding=True,
)
print(f"  Saved: {ae_onnx_path}")

# ─────────────────────────────────────────────────────────────────
# 4. Quick ONNX validation
# ─────────────────────────────────────────────────────────────────
print("\nValidating ONNX models with onnxruntime...")
import onnxruntime as ort

dummy_np = np.random.randn(4, N_FEAT).astype(np.float32)

xgb_sess = ort.InferenceSession(str(xgb_onnx_path))
xgb_out  = xgb_sess.run(None, {xgb_sess.get_inputs()[0].name: dummy_np})
print(f"  XGBoost ONNX output shapes: {[o.shape for o in xgb_out]}")

ae_sess = ort.InferenceSession(str(ae_onnx_path))
ae_out  = ae_sess.run(None, {"features": dummy_np})
print(f"  AE ONNX output shapes      : {[o.shape for o in ae_out]}")

# ─────────────────────────────────────────────────────────────────
# 5. Copy/save metadata
# ─────────────────────────────────────────────────────────────────
print("\nSaving metadata...")
shutil.copy(MODELS_DIR / "ensemble_weights.pkl", OUT_DIR / "ensemble_weights.pkl")
(OUT_DIR / "ensemble_weights.json").write_text(json.dumps({
    "xgb":   float(ensemble_weights["xgb"]),
    "ae":    float(ensemble_weights["ae"]),
    "rules": float(ensemble_weights["rules"]),
}, indent=2))
print(f"  Saved: {OUT_DIR / 'ensemble_weights.json'}")

meta = {
    "xgb_threshold": float(xgb_thr),
    "ae_threshold":  float(ae_thr),
    "feature_names": feat_names,
    "n_features":    N_FEAT,
    "critical_override_score": float(cfg["ensemble"]["critical_override_score"]),
}
joblib.dump(meta, OUT_DIR / "meta.pkl")
(OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
print(f"  Saved: {OUT_DIR / 'meta.pkl'} and meta.json")

# ─────────────────────────────────────────────────────────────────
# Determine XGB output format (native vs skl2onnx differ)
# ─────────────────────────────────────────────────────────────────
n_outputs = len(xgb_out)
print(f"\n  XGBoost ONNX outputs: {n_outputs}")
for i, o in enumerate(xgb_out):
    print(f"    output[{i}] shape={o.shape} dtype={o.dtype}")

if n_outputs == 2 and xgb_out[1].ndim == 2 and xgb_out[1].shape[1] == 2:
    xgb_output_mode = "sklearn"   # output[1][:, 1] -> P(positive)
elif n_outputs == 2 and xgb_out[1].ndim == 1:
    xgb_output_mode = "onnxmltools_1d"  # output[1] -> P(positive) directly
elif n_outputs == 1 and xgb_out[0].ndim == 2 and xgb_out[0].shape[1] == 2:
    xgb_output_mode = "native_2col"   # output[0][:, 1]
else:
    xgb_output_mode = "native"    # sigmoid(output[0].flatten()) -> proba

(OUT_DIR / "export_info.json").write_text(json.dumps({
    "xgb_output_mode": xgb_output_mode,
    "n_features": N_FEAT,
}, indent=2))

print("\nExport complete!")
print(f"All artefacts in: {OUT_DIR}")
print("\nNext step:")
print("  python deploy/onnx_server.py")

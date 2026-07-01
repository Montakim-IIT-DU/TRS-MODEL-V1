"""
Triton Python Backend — TRS Scoring Pipeline.
Dependencies: onnxruntime, numpy, json  (all pre-installed in tritonserver image)

Inputs:
    features           FP32 [batch, 41]  — scaled AML feature vector
    rule_score         FP32 [batch, 1]   — optional, Bangladesh Bank rule-engine
                                            composite score 0-1 (defaults to 0 if
                                            omitted; computed upstream by RuleEngine
                                            since Triton only receives the feature
                                            vector, not the raw transaction fields)
    critical_override   FP32 [batch, 1]  — optional, 1.0 if a critical rule
                                            (BB01/BB11/BB29/BB_SANCTIONS) fired
                                            upstream — forces TRS >= critical_override_score

Outputs:
    trs_score  FP32 [batch, 1]  — 0-100 risk score
    band       BYTES [batch, 1]  — LOW / MEDIUM / HIGH / CRITICAL
    xgb_prob   FP32 [batch, 1]  — XGBoost suspicious probability
    ae_score   FP32 [batch, 1]  — Autoencoder anomaly score 0-1
"""
import json
import numpy as np
from pathlib import Path

import triton_python_backend_utils as pb_utils


def _band(score: float) -> str:
    if score <= 30:  return "LOW"
    if score <= 55:  return "MEDIUM"
    if score <= 75:  return "HIGH"
    return "CRITICAL"


class TritonPythonModel:

    def initialize(self, args):
        import onnxruntime as ort

        model_dir = Path(args["model_repository"]) / args["model_version"]

        # ONNX sessions — try GPU first, fall back to CPU
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.xgb_sess = ort.InferenceSession(
            str(model_dir / "xgboost.onnx"), providers=providers
        )
        self.ae_sess = ort.InferenceSession(
            str(model_dir / "autoencoder.onnx"), providers=providers
        )
        self.xgb_input_name = self.xgb_sess.get_inputs()[0].name

        # Detect XGBoost output format from export_info.json
        info_path = model_dir / "export_info.json"
        self.xgb_out_mode = "sklearn"
        if info_path.exists():
            info = json.loads(info_path.read_text())
            self.xgb_out_mode = info.get("xgb_output_mode", "sklearn")

        # Ensemble weights (JSON — no joblib needed)
        w = json.loads((model_dir / "ensemble_weights.json").read_text())
        self.w_xgb   = float(w["xgb"])
        self.w_ae    = float(w["ae"])
        self.w_rules = float(w.get("rules", 0.0))

        # Metadata
        meta = json.loads((model_dir / "meta.json").read_text())
        self.ae_threshold = float(meta["ae_threshold"])
        self.critical_override_score = float(meta.get("critical_override_score", 80.0))

        pb_utils.Logger.log_info(
            f"[TRS] loaded — w_xgb={self.w_xgb:.3f} w_ae={self.w_ae:.3f} "
            f"w_rules={self.w_rules:.3f} ae_thr={self.ae_threshold:.4f} "
            f"xgb_mode={self.xgb_out_mode}"
        )

    def execute(self, requests):
        responses = []

        for request in requests:
            X = pb_utils.get_input_tensor_by_name(
                request, "features"
            ).as_numpy().astype(np.float32)  # [batch, 41]
            batch_size = X.shape[0]

            # ── Rule engine score (optional input — computed upstream) ─────
            rule_in = pb_utils.get_input_tensor_by_name(request, "rule_score")
            if rule_in is not None:
                rule_score = rule_in.as_numpy().astype(np.float32).reshape(-1)
            else:
                rule_score = np.zeros(batch_size, dtype=np.float32)

            crit_in = pb_utils.get_input_tensor_by_name(request, "critical_override")
            if crit_in is not None:
                critical = crit_in.as_numpy().astype(np.float32).reshape(-1) > 0.5
            else:
                critical = np.zeros(batch_size, dtype=bool)

            # ── XGBoost ONNX ──────────────────────────────────────────────
            xgb_out = self.xgb_sess.run(None, {self.xgb_input_name: X})

            if self.xgb_out_mode == "sklearn" and len(xgb_out) == 2 and xgb_out[1].ndim == 2:
                xgb_prob = xgb_out[1][:, 1].astype(np.float32)
            elif len(xgb_out) == 2 and xgb_out[1].ndim == 1:
                xgb_prob = xgb_out[1].astype(np.float32)
            else:
                raw = xgb_out[0].flatten()
                xgb_prob = (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)

            # ── Autoencoder ONNX ──────────────────────────────────────────
            ae_recon  = self.ae_sess.run(None, {"features": X})[0]
            ae_errors = np.mean((X - ae_recon) ** 2, axis=1)
            ae_score  = np.clip(
                ae_errors / (self.ae_threshold + 1e-9), 0.0, 1.0
            ).astype(np.float32)

            # ── Ensemble (xgb + ae + rules, with critical override) ────────
            trs_score = (
                self.w_xgb * xgb_prob + self.w_ae * ae_score + self.w_rules * rule_score
            ) * 100
            trs_score = np.where(critical, np.maximum(trs_score, self.critical_override_score), trs_score)
            trs_score = np.clip(trs_score, 0.0, 100.0).astype(np.float32)

            # ── Bands (as byte strings) ───────────────────────────────────
            bands = np.array(
                [_band(float(s)) for s in trs_score], dtype=object
            ).reshape(-1, 1)

            responses.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("trs_score", trs_score.reshape(-1, 1)),
                pb_utils.Tensor("band",      bands),
                pb_utils.Tensor("xgb_prob",  xgb_prob.reshape(-1, 1)),
                pb_utils.Tensor("ae_score",  ae_score.reshape(-1, 1)),
            ]))

        return responses

    def finalize(self):
        pb_utils.Logger.log_info("[TRS] model finalized")

"""
Stage 6 — Autoencoder anomaly detector (PyTorch).
Trained on NORMAL transactions only.
Architecture: 41→64→32→16→8 (bottleneck) → 16→32→64→41
BatchNorm + ReLU + Dropout 0.15
Anomaly threshold = 99th percentile of normal val reconstruction errors.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from loguru import logger
import joblib
import yaml


class _Autoencoder(nn.Module):
    def __init__(self, input_dim: int = 41, enc_dims: list[int] = None, dropout: float = 0.15):
        super().__init__()
        enc_dims = enc_dims or [64, 32, 16, 8]

        # encoder
        enc_layers = []
        prev = input_dim
        for dim in enc_dims:
            enc_layers += [nn.Linear(prev, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Dropout(dropout)]
            prev = dim
        self.encoder = nn.Sequential(*enc_layers)

        # decoder (mirror)
        dec_dims = enc_dims[:-1][::-1] + [input_dim]
        dec_layers = []
        for i, dim in enumerate(dec_dims):
            dec_layers.append(nn.Linear(prev, dim))
            if i < len(dec_dims) - 1:
                dec_layers += [nn.BatchNorm1d(dim), nn.ReLU(), nn.Dropout(dropout)]
            prev = dim
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class AutoencoderAnomalyDetector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        ae_cfg = cfg["autoencoder"]
        enc_dims = ae_cfg["architecture"][1:]  # skip input dim, rest are encoder dims
        self.model = _Autoencoder(
            input_dim=ae_cfg["architecture"][0],
            enc_dims=enc_dims,
            dropout=ae_cfg["dropout"],
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.anomaly_threshold: float = 0.0
        self.ae_cfg = ae_cfg

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, X_normal_train: np.ndarray, X_normal_val: np.ndarray) -> "AutoencoderAnomalyDetector":
        """Train on normal transactions only."""
        logger.info(f"Training Autoencoder on {len(X_normal_train):,} normal rows (device={self.device})")

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.ae_cfg["lr"],
            weight_decay=self.ae_cfg["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.ae_cfg["max_epochs"]
        )
        criterion = nn.MSELoss()

        train_ds = TensorDataset(torch.FloatTensor(X_normal_train))
        train_loader = DataLoader(train_ds, batch_size=self.ae_cfg["batch_size"], shuffle=True)

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.ae_cfg["max_epochs"]):
            self.model.train()
            train_loss = 0.0
            for (batch,) in train_loader:
                batch = batch.to(self.device)
                recon = self.model(batch)
                loss = criterion(recon, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(batch)
            train_loss /= len(X_normal_train)

            val_loss = self._compute_loss(X_normal_val, criterion)
            scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1

            if (epoch + 1) % 20 == 0:
                logger.info(f"  Epoch {epoch+1}/{self.ae_cfg['max_epochs']} "
                            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

            if patience_counter >= self.ae_cfg["patience"]:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

        self.model.load_state_dict(best_state)

        # set anomaly threshold = 99th percentile of val normal errors
        val_errors = self._reconstruction_errors(X_normal_val)
        pct = self.ae_cfg["anomaly_percentile"]
        self.anomaly_threshold = float(np.percentile(val_errors, pct))
        logger.success(f"Autoencoder trained. ANOMALY_THRESHOLD={self.anomaly_threshold:.6f} "
                       f"(val {pct}th percentile, n={len(val_errors):,})")
        return self

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def score(self, X: np.ndarray) -> np.ndarray:
        """Return ae_score in [0, 1] — higher = more anomalous."""
        errors = self._reconstruction_errors(X)
        return np.clip(errors / (self.anomaly_threshold + 1e-9), 0.0, 1.0).astype(np.float32)

    def score_single(self, x: np.ndarray) -> float:
        return float(self.score(x.reshape(1, -1))[0])

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        return self._reconstruction_errors(X)

    def _reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        errors = []
        with torch.no_grad():
            for i in range(0, len(X), 512):
                batch = torch.FloatTensor(X[i: i + 512]).to(self.device)
                recon = self.model(batch)
                mse = ((batch - recon) ** 2).mean(dim=1).cpu().numpy()
                errors.append(mse)
        return np.concatenate(errors)

    def _compute_loss(self, X: np.ndarray, criterion: nn.Module) -> float:
        self.model.eval()
        with torch.no_grad():
            t = torch.FloatTensor(X).to(self.device)
            recon = self.model(t)
            return float(criterion(recon, t).item())

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | None = None) -> None:
        path = path or str(Path(self.cfg["paths"]["models_dir"]) / "autoencoder.pt")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self.model.state_dict(),
            "anomaly_threshold": self.anomaly_threshold,
            "ae_cfg": self.ae_cfg,
        }, path)
        logger.success(f"Autoencoder saved to {path}")

    @classmethod
    def load(cls, cfg: dict, path: str | None = None) -> "AutoencoderAnomalyDetector":
        path = path or str(Path(cfg["paths"]["models_dir"]) / "autoencoder.pt")
        obj = cls(cfg)
        ckpt = torch.load(path, map_location=obj.device)
        obj.model.load_state_dict(ckpt["state_dict"])
        obj.anomaly_threshold = ckpt["anomaly_threshold"]
        obj.model.eval()
        logger.info(f"Autoencoder loaded from {path}, threshold={obj.anomaly_threshold:.6f}")
        return obj

    def recalibrate_threshold(self, X_normal_val: np.ndarray) -> float:
        """Daily recalibration — call with fresh normal val transactions."""
        errors = self._reconstruction_errors(X_normal_val)
        pct = self.ae_cfg["anomaly_percentile"]
        self.anomaly_threshold = float(np.percentile(errors, pct))
        logger.info(f"Threshold recalibrated: {self.anomaly_threshold:.6f}")
        return self.anomaly_threshold

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

try:
    import mlflow
    _MLFLOW_AVAILABLE = True
except ImportError:
    _MLFLOW_AVAILABLE = False

LATENT_DIM = 16
HIDDEN_DIMS = [128, 64]
DROPOUT = 0.2
EPOCHS = 50
BATCH_SIZE = 512
LR = 1e-3



class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], latent_dim: int, dropout: float):
        super().__init__()
        enc_layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU()]
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU()]
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        dec_layers.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

    def encode(self, x) -> torch.Tensor:
        return self.encoder(x)


def make_loader(
    X: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    ) -> tuple[DataLoader, np.ndarray, np.ndarray]:
    X_min = X.min(axis=0, keepdims=True)
    X_max = X.max(axis=0, keepdims=True)
    X_scaled = (X - X_min) / (X_max - X_min + 1e-8)
    tensor = torch.tensor(X_scaled, dtype=torch.float32)
    dataset = TensorDataset(tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle), X_min, X_max



def train(
    model: Autoencoder,
    loader: DataLoader,
    epochs: int,
    lr: float,
    device: str,
    use_mlflow: bool = True,
) -> list[float]:
    
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    losses: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)

        epoch_loss /= len(loader.dataset)  
        scheduler.step()
        losses.append(epoch_loss)

        current_lr = scheduler.get_last_lr()[0]

        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}/{epochs}  loss={epoch_loss:.6f}  lr={current_lr:.6f}")

        if use_mlflow and _MLFLOW_AVAILABLE:
            mlflow.log_metrics(
                {"train/loss": epoch_loss, "train/lr": current_lr},
                step=epoch,
            )

    return losses


@torch.no_grad()
def get_embeddings(
    model: Autoencoder,
    X: np.ndarray,
    X_min: np.ndarray,
    X_max: np.ndarray,
    batch_size: int,
    device: str,
) -> np.ndarray:
    model.eval()
    X_scaled = (X - X_min) / (X_max - X_min + 1e-8)
    tensor = torch.tensor(X_scaled, dtype=torch.float32)
    all_z = []
    for i in range(0, len(tensor), batch_size):
        batch = tensor[i: i + batch_size].to(device)
        z = model.encode(batch)
        all_z.append(z.cpu().numpy())
    return np.vstack(all_z)


@torch.no_grad()
def reconstruction_error(
    model: Autoencoder,
    X: np.ndarray,
    X_min: np.ndarray,
    X_max: np.ndarray,
    batch_size: int,
    device: str,
) -> np.ndarray:
    model.eval()
    X_scaled = (X - X_min) / (X_max - X_min + 1e-8)
    tensor = torch.tensor(X_scaled, dtype=torch.float32)
    all_errors = []
    for i in range(0, len(tensor), batch_size):
        batch = tensor[i: i + batch_size].to(device)
        recon, _ = model(batch)
        errors = ((recon - batch) ** 2).mean(dim=1).cpu().numpy()
        all_errors.append(errors)
    return np.concatenate(all_errors)


def save_model(
    path: Path,
    model: Autoencoder,
    X_min: np.ndarray,
    X_max: np.ndarray,
    feat_cols: list[str],
    scaler: StandardScaler,
    feature_weights: np.ndarray,
    latent_dim: int,
    hidden_dims: list[int],
    dropout: float,
    use_mlflow: bool = False,
) -> None:
    checkpoint = {
        "model_state": model.state_dict(),
        "input_dim": model.encoder[0].in_features,
        "hidden_dims": hidden_dims,
        "latent_dim": latent_dim,
        "dropout": dropout,
        "X_min": X_min,
        "X_max": X_max,
        "feat_cols": feat_cols,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "feature_weights": feature_weights,
    }
    torch.save(checkpoint, str(path))
    print(f"Сохранено: {path}")

    if use_mlflow and _MLFLOW_AVAILABLE:
        mlflow.log_artifact(str(path), artifact_path="model")
        print("[MLflow] Модель сохранена как artifact.")


def load_model(path: Path, device: str) -> tuple[Autoencoder, dict]:
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location=device)
    model = Autoencoder(
        ckpt["input_dim"],
        ckpt["hidden_dims"],
        ckpt["latent_dim"],
        ckpt["dropout"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    if "feat_cols" in ckpt and ckpt["feat_cols"] is not None:
        ckpt["feat_cols"] = list(ckpt["feat_cols"])
    return model, ckpt


def apply_saved_scaler(X: np.ndarray, ckpt: dict) -> np.ndarray:
    mean = ckpt.get("scaler_mean")
    scale = ckpt.get("scaler_scale")
    weights = ckpt.get("feature_weights")
    if mean is None or scale is None or weights is None:
        raise ValueError(
            "Checkpoint не содержит scaler/weights. "
            "Обучите модель этим же скриптом с --save-model."
        )
    mean = np.asarray(mean)
    scale = np.asarray(scale)
    weights = np.asarray(weights)
    X_scaled = (X - mean) / (scale + 1e-12)
    return (X_scaled * weights).astype(np.float32)

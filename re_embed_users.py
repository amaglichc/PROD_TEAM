# type: ignore
import contextlib
import numpy as np
import torch
from pathlib import Path
from scripts.autoencoder import load_model
import joblib
from src.application.dto.reembed import ReEmbedUserDTO

try:
    import mlflow
    _MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    _MLFLOW_AVAILABLE = False

MODEL_DEVICE = "cpu"
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "src" / "ml" / "models" / "autoencoder.pt"
SCALER_PATH = BASE_DIR / "src" / "ml" / "models" / "scaler.pkl"
SCALER_ONLINE = BASE_DIR / "src" / "ml" / "models" / "online_scaler.pkl"

model, _ckpt = load_model(MODEL_PATH, MODEL_DEVICE)
MODEL_INPUT_DIM: int | None = getattr(model.encoder[0], "in_features", None)
scaler_online = joblib.load(SCALER_ONLINE)

ONLINE_METRIC_KEYS = ["swipes", "count_likes", "count_dislikes", "inc_tags"]


class EmbeddingException(Exception):
    ...


def normalize_online_metrics(metrics: dict[str, np.ndarray]) -> np.ndarray:
    X = np.stack([metrics[key] for key in ONLINE_METRIC_KEYS], axis=1)
    return scaler_online.transform(X)


def re_embed(data: list[ReEmbedUserDTO], use_mlflow: bool = True) -> dict[str, np.ndarray]:
    user_ids: list[str] = [user.id for user in data]
    feature_vector: np.ndarray = np.array([user.feature_vec[:-4] for user in data])
    online_metrics: dict[str, np.ndarray] = {
        "swipes":         np.array([user.swipes for user in data]),
        "count_likes":    np.array([user.count_likes for user in data]),
        "count_dislikes": np.array([user.count_dislikes for user in data]),
        "inc_tags":       np.array([user.inc_tags for user in data]),
    }

    try:
        X_online = normalize_online_metrics(online_metrics)
        X_combined = np.hstack([feature_vector, X_online])
    except Exception:
            raise EmbeddingException

    if MODEL_INPUT_DIM is not None:
        if feature_vector.shape[1] == MODEL_INPUT_DIM and X_combined.shape[1] != MODEL_INPUT_DIM:
            X_for_model = feature_vector
        elif X_combined.shape[1] == MODEL_INPUT_DIM:
            X_for_model = X_combined
        else:
            X_for_model = feature_vector
    else:
        X_for_model = feature_vector

    should_log = use_mlflow and _MLFLOW_AVAILABLE and mlflow is not None
    exp = "embeddings-autoencoder-online_metrics_re_embed"
    run_name = "log re_embed data"

    if should_log:
        mlflow.set_experiment(exp)

    ctx = (
        mlflow.start_run(run_name=run_name)
        if should_log
        else contextlib.nullcontext()
    )

    with ctx:
        if should_log:
            mlflow.log_params(
                {
                    "model_device": MODEL_DEVICE,
                    "n_users": len(user_ids),
                    "user_ids": str(user_ids)[:500],
                    "trigger": "online_metrics_cron_update",
                    "offline_dim": int(feature_vector.shape[1]),
                    "online_dim": int(X_online.shape[1]),
                    "combined_dim": int(X_combined.shape[1]),
                    "used_input_dim": int(X_for_model.shape[1]),
                }
            )

        try:
            X_tensor = torch.from_numpy(X_for_model).float().to(MODEL_DEVICE)
            model.eval()
            with torch.no_grad():
                encoded = model.encode(X_tensor)
                embeddings = encoded.cpu().numpy()
        except Exception as e:
            if should_log:
                mlflow.set_tag("re_embed/fallback", "1")
                mlflow.set_tag("re_embed/error_type", type(e).__name__)
                mlflow.set_tag("re_embed/error", str(e)[:500])
            raise EmbeddingException

        if should_log:
            mlflow.log_metrics(
                {
                    "embed/dim": float(embeddings.shape[1]),
                    "embed/n_vectors": float(embeddings.shape[0]),
                }
            )

    return {uid: embeddings[i] for i, uid in enumerate(user_ids)}
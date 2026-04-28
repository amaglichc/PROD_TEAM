try:
    import mlflow
    _MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    _MLFLOW_AVAILABLE = False


def compute_n2(swipes: float, common_n2: float) -> float:
    return common_n2 / swipes if swipes > 0 else 0.0


def log_metric(n_swipes_avg: float, n_common_avg: float) -> float:
    ratio = compute_n2(n_swipes_avg, n_common_avg)

    if _MLFLOW_AVAILABLE and mlflow is not None:
        mlflow.set_experiment("embeddings-autoencoder-quality-metrics")  

        with mlflow.start_run(run_name="log n2 ratio"):
            mlflow.log_metrics(
                {
                    "quality/n_swipes_avg": float(n_swipes_avg),
                    "quality/n_common_tags_gr2_avg": float(n_common_avg),
                    "quality/n2_ratio": ratio,
                }
            )

    return ratio
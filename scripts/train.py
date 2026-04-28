from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch

try:
    import mlflow

    _MLFLOW_AVAILABLE = True
except ImportError:
    _MLFLOW_AVAILABLE = False

from autoencoder import (
    BATCH_SIZE,
    DROPOUT,
    EPOCHS,
    HIDDEN_DIMS,
    LATENT_DIM,
    LR,
    Autoencoder,
    apply_saved_scaler,
    get_embeddings,
    load_model,
    make_loader,
    reconstruction_error,
    save_model,
    train,
)
from db import (
    connect_pg,
    ensure_feature_vector_column,
    init_db,
    insert_embeddings,
    validate_table_name,
    vector_literal,
)
from features import (
    add_user_tag_lists,
    build_features,
    load_tag_rules,
    prepare_feature_matrix,
)
from llm import generate_llm_texts


def iter_files(data_dir: Path, start: int, end: int, pattern: str) -> list[Path]:
    return [data_dir / pattern.format(i=i) for i in range(start, end + 1)]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build features, embed, save to pgvector"
    )

    parser.add_argument("--data-dir", type=Path, required=False)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=266)
    parser.add_argument("--pattern", type=str, default="transaction_{i}_new.csv")
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--tags", type=Path, default=Path("scripts/merchant_tags.yaml"))
    parser.add_argument("--limit-users", type=int, default=0)
    parser.add_argument("--strict-missing", action="store_true")

    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--mode", choices=["train", "infer"], default="train")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--save-model", type=Path, default=None)
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    parser.add_argument(
        "--hidden-dims", type=str, default=",".join(map(str, HIDDEN_DIMS))
    )
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)

    parser.add_argument("--mlflow", action="store_true", help="Включить MLflow логгинг")
    parser.add_argument(
        "--mlflow-experiment", type=str, default="embeddings-autoencoder"
    )
    parser.add_argument("--mlflow-run-name", type=str, default=None)

    parser.add_argument("--llm-url", type=str, default=None)
    parser.add_argument("--llm-skip", action="store_true")
    parser.add_argument("--llm-max-new-tokens", type=int, default=200)
    parser.add_argument("--llm-temperature", type=float, default=0.7)
    parser.add_argument("--llm-timeout", type=int, default=30)
    parser.add_argument("--llm-log-every", type=int, default=100)
    parser.add_argument("--llm-log-samples", type=int, default=3)

    parser.add_argument("--pg-dsn", type=str, default=None)
    parser.add_argument("--table", type=str, default="users")
    parser.add_argument("--init-db", action="store_true")
    parser.add_argument("--upsert", action="store_true")
    parser.add_argument("--db-log-samples", type=int, default=3)

    args = parser.parse_args()

    device = "cpu"
    hidden_dims = [int(x) for x in args.hidden_dims.split(",") if x.strip()]
    table = validate_table_name(args.table)

    use_mlflow = args.mlflow and _MLFLOW_AVAILABLE and args.mode == "train"
    if args.mlflow and not _MLFLOW_AVAILABLE:
        print("mlflow не установлен")
    if use_mlflow:
        mlflow.set_experiment(args.mlflow_experiment)
        mlflow.start_run(run_name=args.mlflow_run_name)
        mlflow.log_params(
            {
                "latent_dim": args.latent_dim,
                "hidden_dims": ",".join(map(str, hidden_dims)),
                "dropout": args.dropout,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "device": device,
            }
        )
        run = mlflow.active_run()
        print(
            f"[MLflow] Run: {run.info.run_name or run.info.run_id}  Experiment: {args.mlflow_experiment}"
        )

    # ── Postgres ─────────────────────────────────────────────────────────────
    dsn = args.pg_dsn or os.getenv("PG_DSN")
    if not dsn:
        raise SystemExit("Укажите --pg-dsn или задайте PG_DSN.")
    conn, execute_values = connect_pg(dsn)
    if args.init_db:
        init_db(
            conn, table, args.latent_dim
        ) 
    rules = load_tag_rules(args.tags)
    if args.file is not None:
        if not args.file.exists():
            raise SystemExit(f"Файл не найден: {args.file}")
        existing = [args.file]
    else:
        if args.data_dir is None:
            raise SystemExit("Укажите --data-dir или --file.")
        files = iter_files(args.data_dir, args.start, args.end, args.pattern)
        existing = [p for p in files if p.exists()]
        missing = [p for p in files if not p.exists()]
        for p in missing:
            msg = f"Файл не найден: {p}"
            if args.strict_missing:
                raise SystemExit(msg)
            print(f"⚠️  {msg} (пропуск)")
        if not existing:
            raise SystemExit("Не найдено ни одного CSV файла для обработки.")

    print(f"Файлов найдено: {len(existing)}")

    # ── Фичи ─────────────────────────────────────────────────────────────────
    lf = pl.scan_csv(existing, infer_schema_length=100_000)
    features = build_features(lf, rules).collect()
    features = add_user_tag_lists(features, rules)
    if args.limit_users > 0:
        features = features.head(args.limit_users)

    n_users = len(features)
    print(f"Пользователей: {n_users}")
    if use_mlflow:
        mlflow.log_metrics({"data/n_users": n_users, "data/n_files": len(existing)})

    user_ids = features["party_rk"].to_list()
    user_tag_vectors = [
        [str(t) for t in tags] if tags is not None else []
        for tags in features["user_tags"].to_list()
    ]

    if args.llm_skip:
        llm_texts: list[str] = ["" for _ in user_ids]
    else:
        llm_url = args.llm_url or os.getenv("LLM_URL")
        if not llm_url:
            raise SystemExit(
                "--llm-url"
            )
        llm_texts = generate_llm_texts(
            user_tag_vectors,
            llm_url,
            args.llm_max_new_tokens,
            args.llm_temperature,
            args.llm_timeout,
            user_ids,
            args.llm_log_every,
            args.llm_log_samples,
        )
    llm_texts = [t if t is not None else "" for t in llm_texts]

    features_for_embed = features

    if args.mode == "infer":
        if not args.model:
            raise SystemExit("Для --mode infer нужен --model.")
        model, ckpt = load_model(args.model, device)
        model.eval()
        feat_cols = ckpt.get("feat_cols")
        if feat_cols:
            for c in feat_cols:
                if c not in features_for_embed.columns:
                    features_for_embed = features_for_embed.with_columns(
                        pl.lit(0.0).alias(c)
                    )
            features_for_embed = features_for_embed.select(["party_rk"] + feat_cols)
        X_raw = (
            features_for_embed.select(
                [c for c in features_for_embed.columns if c != "party_rk"]
            )
            .fill_nan(0)
            .fill_null(0)
            .to_numpy()
        )
        X = apply_saved_scaler(X_raw, ckpt)
        X_min = np.asarray(ckpt["X_min"])
        X_max = np.asarray(ckpt["X_max"])
        feat_cols = feat_cols or [
            c for c in features_for_embed.columns if c != "party_rk"
        ]

    else:
        X, feat_cols, feature_weights, scaler, idf_weights = prepare_feature_matrix(
            features_for_embed
        )
        loader, X_min, X_max = make_loader(X, args.batch_size)

        model = Autoencoder(
            input_dim=X.shape[1],
            hidden_dims=hidden_dims,
            latent_dim=args.latent_dim,
            dropout=args.dropout,
        )

        if use_mlflow:
            mlflow.log_metrics(
                {
                    "model/input_dim": float(X.shape[1]),
                    "model/n_features": float(len(feat_cols)),
                }
            )

        print("Обучение:")
        losses = train(
            model, loader, args.epochs, args.lr, device, use_mlflow=use_mlflow
        )

        recon_errors = reconstruction_error(
            model, X, X_min, X_max, args.batch_size, device
        )
        final_metrics = {
            "final/train_loss": losses[-1],
            "final/recon_error_mean": float(recon_errors.mean()),
            "final/recon_error_std": float(recon_errors.std()),
            "final/recon_error_p95": float(np.percentile(recon_errors, 95)),
        }
        print(
            f"Финал: loss={final_metrics['final/train_loss']:.6f}  "
            f"recon_err_mean={final_metrics['final/recon_error_mean']:.6f}"
        )
        if use_mlflow:
            mlflow.log_metrics(final_metrics)

        if args.save_model:
            save_model(
                args.save_model,
                model,
                X_min,
                X_max,
                feat_cols,
                scaler,
                feature_weights,
                args.latent_dim,
                hidden_dims,
                args.dropout,
                use_mlflow=use_mlflow,
            )

    embeddings = get_embeddings(model, X, X_min, X_max, args.batch_size, device)

    if use_mlflow:
        mlflow.log_metrics(
            {
                "embed/dim": float(embeddings.shape[1]),
                "embed/n_vectors": float(embeddings.shape[0]),
            }
        )

    if args.db_log_samples > 0:
        for i in range(min(args.db_log_samples, n_users)):
            party_rk = str(user_ids[i])
            tags = user_tag_vectors[i]
            llm_text = llm_texts[i]
            print(
                f"[DB sample] party_rk={party_rk} tags={tags} llm_text={llm_text}",
                flush=True,
            )

    print(
        f"[DB] rows={n_users} tags_nonempty={sum(1 for t in user_tag_vectors if t)} "
        f"texts_nonempty={sum(1 for t in llm_texts if t)}",
        flush=True,
    )

    ensure_feature_vector_column(conn, table, X.shape[1])

    db_batch_size = 100
    total_inserted = 0
    batch: list[tuple] = []
    for i in range(n_users):
        batch.append(
            (
                str(user_ids[i]),
                vector_literal(embeddings[i]),
                user_tag_vectors[i],
                llm_texts[i],
                vector_literal(X[i]),
            )
        )
        if len(batch) >= db_batch_size:
            insert_embeddings(
                conn,
                execute_values,
                table,
                batch,
                args.upsert,
                with_feature_vector=True,
            )
            total_inserted += len(batch)
            print(f"[DB] inserted {total_inserted}/{n_users}", flush=True)
            batch.clear()

    if batch:
        insert_embeddings(
            conn,
            execute_values,
            table,
            batch,
            args.upsert,
            with_feature_vector=True,
        )
        total_inserted += len(batch)
        print(f"[DB] inserted {total_inserted}/{n_users}", flush=True)

    print(f"Записано {total_inserted} строк в {table}")

    conn.close()

    if use_mlflow:
        mlflow.end_run()

    print("Готово.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

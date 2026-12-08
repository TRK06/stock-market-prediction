"""
Training pipeline for the stock-market prediction model.

Steps
-----
1. Download & prepare data for every ticker (warm-up included automatically).
2. Concatenate, chronologically sort, split into train / test sets.
3. Scale features (StandardScaler fitted on *train* only).
4. Train XGBoost and LightGBM on the **full** training set (no chunking).
5. Evaluate on the held-out test set.
6. Save the best model as ``saved_model/best_model.pkl``.
"""

import gc
import json
import os
import time
import logging

import joblib
import numpy as np
import pandas as pd
import psutil
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from utils.data_loader import (
    get_prepared_data,
    create_labels,
    extract_scale_invariant_features,
    FEATURE_NAMES,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Memory helper
# ---------------------------------------------------------------------------
def get_memory_usage_gb() -> float:
    """Current RSS in GB."""
    return psutil.Process().memory_info().rss / (1024 ** 3)


# ---------------------------------------------------------------------------
# Ticker universe
# ---------------------------------------------------------------------------
TRAIN_TICKERS = [
    # Information Technology
    "TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS", "LTIM.NS",
    # Financial Services
    "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "AXISBANK.NS", "KOTAKBANK.NS",
    "BAJFINANCE.NS", "BAJAJFINSV.NS", "INDUSINDBK.NS", "SBILIFE.NS", "HDFCLIFE.NS",
    # Energy & Utilities
    "RELIANCE.NS", "NTPC.NS", "POWERGRID.NS", "ONGC.NS", "COALINDIA.NS", "BPCL.NS",
    # Automobile
    "M&M.NS", "MARUTI.NS", "TATAMOTORS.NS", "EICHERMOT.NS", "HEROMOTOCO.NS",
    # Consumer Goods & Retail
    "ITC.NS", "HINDUNILVR.NS", "TITAN.NS", "NESTLEIND.NS", "TATACONSUM.NS",
    "BRITANNIA.NS", "TRENT.NS",
    # Healthcare & Pharma
    "SUNPHARMA.NS", "CIPLA.NS", "DRREDDY.NS", "APOLLOHOSP.NS", "DIVISLAB.NS",
    # Metals, Mining & Materials
    "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "ADANIENT.NS",
    "ULTRACEMCO.NS", "GRASIM.NS",
    # Infrastructure, Telecom & Defence
    "LT.NS", "BHARTIARTL.NS", "ADANIPORTS.NS", "BEL.NS", "ASIANPAINT.NS",
]

START_DATE = "2020-01-01"
END_DATE = "2026-07-20"

print(
    f"Configured training on {len(TRAIN_TICKERS)} NIFTY 50 companies  "
    f"({START_DATE} → {END_DATE})"
)


# ---------------------------------------------------------------------------
# 1. Data collection
# ---------------------------------------------------------------------------
def collect_and_prepare_dataset() -> pd.DataFrame:
    """Download, compute indicators, label, and extract features per ticker.

    Each ticker is processed independently through ``get_prepared_data``
    which internally calls ``download_stock_data`` (with warm-up) →
    ``preprocess_data`` → ``add_all_indicators`` → ``create_labels`` →
    ``extract_scale_invariant_features``.

    Returns a single concatenated DataFrame with a ``Ticker`` column.
    """
    logger.info("Collecting data for %d tickers …", len(TRAIN_TICKERS))
    all_features: list[pd.DataFrame] = []

    for ticker in TRAIN_TICKERS:
        try:
            logger.info("  Processing %s …", ticker)
            feature_df, _ = get_prepared_data(ticker, START_DATE, END_DATE)
            if len(feature_df) > 100:
                feature_df["Ticker"] = ticker
                all_features.append(feature_df)
            else:
                logger.warning("  Skipping %s: only %d rows.", ticker, len(feature_df))
        except Exception as exc:
            logger.error("  Failed %s: %s", ticker, exc)

        # Periodic GC
        gc.collect()

    if not all_features:
        raise ValueError("No usable data collected – check network / tickers.")

    full_df = pd.concat(all_features, axis=0).sort_index()

    logger.info(
        "Dataset ready — %d samples, %d features, %d tickers, %s → %s",
        len(full_df),
        len(full_df.columns),
        full_df["Ticker"].nunique(),
        full_df.index.min().date(),
        full_df.index.max().date(),
    )
    return full_df


# ---------------------------------------------------------------------------
# 2. Training
# ---------------------------------------------------------------------------
def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    models: dict,
) -> dict:
    """Train each model on the **full** training set (no chunking)."""
    trained = {}
    for name, model in models.items():
        logger.info("  Training %s on %d samples …", name, X_train.shape[0])
        t0 = time.time()
        try:
            model.fit(X_train, y_train)
            trained[name] = model
            logger.info("    %s trained in %.2fs", name, time.time() - t0)
        except Exception as exc:
            logger.error("    %s training failed: %s", name, exc)
    return trained


# ---------------------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------------------
def evaluate_models(
    trained_models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Evaluate every trained model on the held-out test set."""
    metrics: dict = {}
    for name, model in trained_models.items():
        try:
            preds = model.predict(X_test)
            probs = (
                model.predict_proba(X_test)
                if hasattr(model, "predict_proba")
                else None
            )
            acc = accuracy_score(y_test, preds)
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_test, preds, average="macro"
            )
            try:
                auc = (
                    roc_auc_score(y_test, probs, multi_class="ovr", average="macro")
                    if probs is not None
                    else 0.5
                )
            except Exception:
                auc = 0.5

            metrics[name] = {
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1": round(float(f1), 4),
                "ROC_AUC": round(float(auc), 4),
            }
            print(f"\n{name} Test Performance:")
            for k, v in metrics[name].items():
                print(f"  {k}: {v:.4f}")
        except Exception as exc:
            logger.error("  Evaluation failed for %s: %s", name, exc)
    return metrics


# ---------------------------------------------------------------------------
# 4. Orchestrator
# ---------------------------------------------------------------------------
def train_and_evaluate_models() -> bool:
    """Main entry point: collect → split → train → evaluate → save."""
    print("=" * 80)
    print("STARTING MODEL TRAINING")
    print("=" * 80)

    try:
        # --- 1. Data ---
        print("\n1. Collecting and preparing dataset …")
        full_df = collect_and_prepare_dataset()

        # --- 2. Features / target ---
        print("\n2. Splitting features and target …")
        if "Target" not in full_df.columns:
            raise ValueError("Target column missing.")

        X = full_df.drop(columns=["Target", "Ticker"], errors="ignore")
        y = full_df["Target"]

        print(f"   Samples : {len(X)}")
        print(f"   Features: {X.shape[1]}")
        print(f"   Classes : {y.nunique()}")
        print(f"   Distribution:\n{y.value_counts().sort_index().to_string()}")

        # --- 3. Chronological train / test split (80 / 20) ---
        print("\n3. Chronological train / test split …")
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        print(f"   Train: {len(X_train)}  ({X_train.index.min().date()} → "
              f"{X_train.index.max().date()})")
        print(f"   Test:  {len(X_test)}  ({X_test.index.min().date()} → "
              f"{X_test.index.max().date()})")

        # --- 4. Scaling (fit on train only) ---
        print("\n4. Scaling features …")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # --- 5. Define models ---
        print("\n5. Defining models …")
        models = {
            "XGBoost": xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                objective="multi:softprob",
                num_class=3,
            ),
            "LightGBM": lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=-1,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                objective="multiclass",
                num_class=3,
                verbose=-1,
            ),
        }

        # --- 6. Train ---
        print("\n6. Training models on full training set …")
        trained_models = train_models(X_train_scaled, y_train, models)

        # --- 7. Evaluate on test ---
        print("\n7. Evaluating on held-out test set …")
        test_metrics = evaluate_models(trained_models, X_test_scaled, y_test)

        # --- 8. Save best model ---
        print("\n8. Saving best model …")
        os.makedirs("saved_model", exist_ok=True)

        best_name = max(test_metrics, key=lambda n: test_metrics[n]["F1"])
        best_f1 = test_metrics[best_name]["F1"]
        print(f"   Best model: {best_name}  (F1 = {best_f1:.4f})")

        best_model = trained_models[best_name]

        # Always save as best_model.pkl so predict.py can find it
        joblib.dump(best_model, "saved_model/best_model.pkl")
        joblib.dump(scaler, "saved_model/scaler.pkl")

        metadata = {
            "best_model_name": best_name,
            "feature_names": X.columns.tolist(),
            "training_date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_date_range": [
                str(X_train.index.min().date()),
                str(X_train.index.max().date()),
            ],
            "test_date_range": [
                str(X_test.index.min().date()),
                str(X_test.index.max().date()),
            ],
            "metrics": test_metrics,
        }
        with open("saved_model/metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        print("   saved_model/best_model.pkl")
        print("   saved_model/scaler.pkl")
        print("   saved_model/metadata.json")

        print("\n" + "=" * 80)
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 80)

    except Exception as exc:
        logger.error("Training failed: %s", exc, exc_info=True)
        return False

    return True


if __name__ == "__main__":
    train_and_evaluate_models()

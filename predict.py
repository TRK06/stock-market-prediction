"""
Prediction module – loads a trained model and generates a BUY / HOLD / SELL
recommendation for any given ticker.

The feature-engineering pipeline is *identical* to training: we call the same
``download_stock_data`` → ``preprocess_data`` → ``add_all_indicators`` →
``extract_scale_invariant_features`` chain, guaranteeing consistent indicator
warm-up and feature definitions.
"""

import os
import json
import logging

import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from utils.data_loader import (
    download_stock_data,
    preprocess_data,
    extract_scale_invariant_features,
    validate_feature_schema,
    FEATURE_NAMES,
    WARMUP_CALENDAR_DAYS,
)
from utils.indicators import add_all_indicators
from utils.portfolio import calculate_risk_score
from utils.nifty50 import resolve_ticker

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model artefact paths
# ---------------------------------------------------------------------------
SAVED_MODEL_DIR = "saved_model"
MODEL_PATH = os.path.join(SAVED_MODEL_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(SAVED_MODEL_DIR, "scaler.pkl")
SHAP_PATH = os.path.join(SAVED_MODEL_DIR, "shap_explainer.pkl")
METADATA_PATH = os.path.join(SAVED_MODEL_DIR, "metadata.json")


# ---------------------------------------------------------------------------
# Load artefacts
# ---------------------------------------------------------------------------
def load_prediction_pipeline():
    """Load model, scaler, (optional) SHAP explainer, and metadata."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}'.  Run train.py first."
        )
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Scaler file not found at '{SCALER_PATH}'.  Run train.py first."
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    explainer = None
    if os.path.exists(SHAP_PATH):
        try:
            explainer = joblib.load(SHAP_PATH)
        except Exception as exc:
            logger.warning("Failed to load SHAP explainer: %s", exc)

    metadata = {}
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r") as f:
            metadata = json.load(f)

    return model, scaler, explainer, metadata


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
def predict_ticker(ticker: str):
    """Generate a recommendation for *ticker*.

    Uses the **same** ``download_stock_data`` function as training, which
    automatically prepends ``WARMUP_CALENDAR_DAYS`` of extra history so that
    all rolling indicators are fully warmed up.

    Returns
    -------
    result : dict   – prediction payload.
    indicators_df : pd.DataFrame – full indicator DataFrame for charting.
    """
    # 0 — Resolve ticker
    resolved_symbol, company_name, sector, currency = resolve_ticker(ticker)

    # 1 — Load pipeline artefacts
    model, scaler, explainer, metadata = load_prediction_pipeline()
    feature_names = metadata.get("feature_names", FEATURE_NAMES)
    model_name = metadata.get("best_model_name", "Unknown")

    # 2 — Download historical data
    #     download_stock_data already prepends WARMUP_CALENDAR_DAYS,
    #     so the "usable start" can be today minus a small window; the warm-up
    #     is handled internally.
    end_date = datetime.today()
    start_date = end_date - timedelta(days=30)  # we only need the last row's features

    logger.info("Fetching live data for %s (input: %s) …", resolved_symbol, ticker)
    print(f"Fetching live data for {resolved_symbol} (input: {ticker})...")

    try:
        raw_df = download_stock_data(
            resolved_symbol,
            start_date.strftime("%Y-%m-%d"),
            end_date.strftime("%Y-%m-%d"),
        )
    except ValueError:
        # Fallback: try NSE suffix for Indian equities
        if not (
            resolved_symbol.endswith(".NS")
            or resolved_symbol.endswith(".BO")
            or resolved_symbol.startswith("^")
        ):
            alt_sym = f"{resolved_symbol}.NS"
            print(f"Attempting fallback to NSE ticker {alt_sym}...")
            raw_df = download_stock_data(
                alt_sym,
                start_date.strftime("%Y-%m-%d"),
                end_date.strftime("%Y-%m-%d"),
            )
            resolved_symbol = alt_sym
            currency = "₹"
            if sector == "Equities":
                sector = "Indian Equities"
        else:
            raise ValueError(
                f"Could not retrieve stock data for '{ticker}'.  "
                "For Indian stocks, try adding .NS (e.g. RELIANCE.NS)."
            )

    if raw_df.empty:
        raise ValueError(
            f"Could not retrieve stock data for '{ticker}'.  "
            "For Indian stocks, try adding .NS (e.g. RELIANCE.NS) "
            "or select from the NIFTY 50 list."
        )

    # 3 — Preprocess → Indicators → Features (same as training)
    preprocessed_df = preprocess_data(raw_df)
    indicators_df = add_all_indicators(preprocessed_df)
    features_full = extract_scale_invariant_features(indicators_df)

    if features_full.empty:
        raise ValueError(
            f"Not enough historical data to generate features for {ticker}"
        )

    # Take only the latest row (the prediction point)
    latest_date = features_full.index[-1]
    latest_features_row = (
        features_full.loc[[latest_date]].drop(columns=["Target"], errors="ignore")
    )

    # Re-order to match training feature order and validate schema
    try:
        latest_features_row = latest_features_row[feature_names]
    except KeyError as exc:
        raise ValueError(
            f"Feature mismatch between model and live data: {exc}"
        ) from exc
    validate_feature_schema(latest_features_row, feature_names)

    # 4 — Risk analysis
    risk_score, risk_category = calculate_risk_score(indicators_df)

    latest_close = float(indicators_df["Close"].iloc[-1])
    prev_close = (
        float(indicators_df["Close"].iloc[-2])
        if len(indicators_df) > 1
        else latest_close
    )
    price_change = latest_close - prev_close
    price_change_pct = (price_change / prev_close) * 100

    # 5 — Scale & Predict
    scaled_row = scaler.transform(latest_features_row)
    pred_class = int(model.predict(scaled_row)[0])
    probs = model.predict_proba(scaled_row)[0]
    confidence = float(probs[pred_class])

    label_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
    signal = label_map[pred_class]

    # 6 — SHAP explanations (optional)
    shap_explanation = {}
    if explainer is not None:
        try:
            shap_values = explainer.shap_values(scaled_row)
            if isinstance(shap_values, list):
                cls_shap = shap_values[pred_class][0]
            elif len(shap_values.shape) == 3:
                cls_shap = shap_values[0, :, pred_class]
            else:
                cls_shap = shap_values[0]

            feat_contribs = dict(
                zip(feature_names, [float(v) for v in cls_shap])
            )
            sorted_contribs = sorted(
                feat_contribs.items(), key=lambda x: abs(x[1]), reverse=True
            )
            shap_explanation = dict(sorted_contribs)
        except Exception as exc:
            logger.warning("Failed to generate SHAP values: %s", exc)
            shap_explanation = {"error": f"SHAP calculation error: {exc}"}

    # 7 — Assemble result
    result = {
        "ticker": ticker.upper().strip(),
        "symbol": resolved_symbol,
        "company_name": company_name,
        "sector": sector,
        "currency": currency,
        "date": latest_date.strftime("%Y-%m-%d"),
        "current_price": round(latest_close, 2),
        "change": round(price_change, 2),
        "change_pct": round(price_change_pct, 2),
        "recommendation": signal,
        "confidence": round(confidence * 100, 2),
        "risk_score": risk_score,
        "risk_category": risk_category,
        "model_used": model_name,
        "shap_values": shap_explanation,
        "features": {
            k: float(v) for k, v in latest_features_row.iloc[0].to_dict().items()
        },
    }

    return result, indicators_df

"""Score insurance customers with the saved PRCP-1010 model and build a ranked marketing list.

Usage:
    python predict.py data/train.csv --out outputs/scored_customers.csv
"""
import argparse

import joblib
import numpy as np
import pandas as pd


def prepare_features(frame: pd.DataFrame, features: list) -> pd.DataFrame:
    """Same steps as the notebook: -1 -> NaN, drop ps_calc_*, add engineered features."""
    f = frame.drop(columns=[c for c in frame.columns if c.startswith("ps_calc") or c in ("id", "target")],
                   errors="ignore")
    f = f.replace(-1, np.nan)
    f["missing_count"] = f.isna().sum(axis=1)
    f["car13_x_reg03"] = f["ps_car_13"] * f["ps_reg_03"]
    return f[features]


def tier(rank_pct: float) -> str:
    if rank_pct <= 0.10:
        return "Tier 1 - personal agent call"
    if rank_pct <= 0.30:
        return "Tier 2 - phone / WhatsApp campaign"
    if rank_pct <= 0.60:
        return "Tier 3 - low-cost email / SMS"
    return "Tier 4 - no paid outreach"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="customer file in the same format as train.csv (target column optional)")
    ap.add_argument("--model", default="models/insurance_claim_model.joblib")
    ap.add_argument("--out", default="outputs/scored_customers.csv")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    data = pd.read_csv(args.csv)
    X = prepare_features(data, bundle["features"])
    prob = bundle["model"].predict_proba(X)[:, 1]

    out = pd.DataFrame({"id": data["id"] if "id" in data else np.arange(len(data)),
                        "probability": prob,
                        "predicted_positive": (prob >= bundle["threshold"]).astype(int)})
    out["rank_pct"] = out["probability"].rank(ascending=False, pct=True)
    out["campaign_tier"] = out["rank_pct"].apply(tier)
    out = out.sort_values("probability", ascending=False)
    out.to_csv(args.out, index=False)

    print(out["campaign_tier"].value_counts().sort_index().to_string())
    print(f"\nModel: {bundle['model_name']} | threshold {bundle['threshold']:.4f}")
    print(f"Saved {len(out):,} scored customers to {args.out}")


if __name__ == "__main__":
    main()

import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from features import build_features, FEATURES

def main():
    raw = pd.read_parquet(ROOT / "data/raw/all_leagues.parquet")
    feat = build_features(raw)
    
    # Create the new Over/Under 2.5 target
    feat["target_ou"] = (feat["FTHG"] + feat["FTAG"] > 2.5).astype(int)
    
    # Drop rows missing features or the new target
    train = feat.dropna(subset=FEATURES + ["target_ou"]).copy()
    
    # --- 1. Train the 1X2 Model (Multi-class) ---
    X, y = train[FEATURES], train["result"]
    base_model = Pipeline(steps=[
        ('preprocessor', ColumnTransformer(
            transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), ['league'])],
            remainder='passthrough'
        )),
        ('classifier', LogisticRegression(max_iter=2000))
    ])
    model_1x2 = CalibratedClassifierCV(base_model, method="isotonic", cv=3)
    model_1x2.fit(X, y)
    
    # --- 2. Train the Over/Under 2.5 Model (Binary) ---
    X_ou, y_ou = train[FEATURES], train["target_ou"]
    ou_base = Pipeline(steps=[
        ('preprocessor', ColumnTransformer(
            transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), ['league'])],
            remainder='passthrough'
        )),
        ('classifier', LogisticRegression(max_iter=2000))
    ])
    model_ou = CalibratedClassifierCV(ou_base, method="isotonic", cv=3)
    model_ou.fit(X_ou, y_ou)

    # Save BOTH models in the same bundle
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(
        {"model": model_1x2, "ou_model": model_ou, "features": FEATURES}, 
        ROOT / "models/multi_league_model.joblib"
    )
    print(f"Trained on {len(train)} matches. Saved 1X2 and O/U models.")

if __name__ == "__main__":
    main()
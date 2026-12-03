import joblib, pandas as pd, os, pathlib
from database import get_engine, save_predictions
from live_predictor import fetch_live_predictions
from market_generator import generate_scoreline_markets
from telegram_notifier import send_telegram_alert

ROOT = pathlib.Path(__file__).resolve().parents[1]

def main():
    feat = pd.read_parquet(ROOT / "data/processed/features.parquet")
    bundle = joblib.load(ROOT / "models/multi_league_model.joblib")
    model, model_ou = bundle["model"], bundle["ou_model"]

    live_df, _ = fetch_live_predictions(model, model_ou, feat)

    if live_df.empty or "Error" in live_df.columns:
        print("No live fixtures found today.")
        return

    save_predictions(live_df)
    
    # Process and send Telegram alert
    if send_telegram_alert(live_df.head(10)): # Send top 10 matches
        print("Telegram alert sent successfully!")
    else:
        print("Telegram notification skipped (missing credentials).")

if __name__ == "__main__":
    main()
import os, requests
import streamlit as st

def send_telegram_alert(df_markets, league_name="Top Leagues"):
    """Sends formatted match predictions to your Telegram chat."""
    token = os.getenv("TELEGRAM_BOT_TOKEN") or st.secrets.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or st.secrets.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        return False

    text = f"⚽ <b>{league_name} Predictions</b>\n\n"
    for _, row in df_markets.iterrows():
        text += (
            f"<b>{row['HomeTeam']} vs {row['AwayTeam']}</b>\n"
            f"🏆 1X2: Home {row['Home Win %']}% | Draw {row['Draw %']}% | Away {row['Away Win %']}%\n"
            f"🥅 Goals: Over 2.5 ({row['Over 2.5 %']}%) | BTTS ({row['BTTS Yes']}%)\n"
            f"🔮 Top Score: {row['Top 3 Exact Scores']}\n"
            f"➖➖➖➖➖➖➖➖\n"
        )

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
    response = requests.post(url, json=payload, timeout=10)
    return response.status_code == 200
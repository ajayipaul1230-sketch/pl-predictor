import os, requests
import streamlit as st

def send_telegram_alert(df_markets, league_name="Top Leagues"):
    """Sends formatted match predictions to your Telegram chat."""
    # Safely get credentials for both local and GitHub/Streamlit
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    
    if not token or not chat_id:
        try:
            token = st.secrets.get("TELEGRAM_BOT_TOKEN", token)
            chat_id = st.secrets.get("TELEGRAM_CHAT_ID", chat_id)
        except Exception:
            pass

    if not token or not chat_id:
        print("Telegram credentials missing. Skipping.")
        return False

    text = f"⚽ <b>{league_name} Predictions</b>\n\n"
    for _, row in df_markets.iterrows():
        text += (
            f"<b>{row['HomeTeam']} vs {row['AwayTeam']}</b>\n"
            f"🏆 1X2: Home {row['Home Win %']}% | Draw {row['Draw %']}% | Away {row['Away Win %']}%\n"
            f"🥅 Goals: Over 2.5 ({row['Over 2.5 %']}%)\n"
        )
        
        # Only add BTTS if it actually exists in the dataframe
        if 'BTTS Yes' in row and pd.notna(row['BTTS Yes']):
             text += f"🔮 BTTS: Yes ({row['BTTS Yes']}%)\n"
             
        text += "➖➖➖➖➖➖➖➖\n"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
    response = requests.post(url, json=payload, timeout=10)
    
    if response.status_code != 200:
        print(f"Telegram Error: {response.text}")
        
    return response.status_code == 200
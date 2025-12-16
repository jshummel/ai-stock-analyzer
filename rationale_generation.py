import pandas as pd
import requests
from typing import Dict

from config import Config


# helper to translate raw prediction and news results into a compact json payload
# that the llm can easily read when writing a human explanation
def _format_llm_inputs(results: Dict) -> Dict:
    action = results.get('timeframe_action', {}) or {}
    timeframe_days = results.get('timeframe_days')
    latest_price = results.get('latest_price')
    target_df = results.get('target_df')

    last_snapshot = {}
    last_date_str = None
    if isinstance(target_df, pd.DataFrame) and not target_df.empty:
        last_row = target_df.iloc[-1]
        last_date = target_df.index[-1]
        last_date_str = last_date.strftime('%Y-%m-%d') if hasattr(last_date, 'strftime') else str(last_date)
        for col in ['Close', 'Open', 'High', 'Low', 'Volume']:
            if col in target_df.columns and pd.notna(last_row.get(col)):
                val = float(last_row[col]) if pd.notna(last_row[col]) else None
                if val is not None:
                    last_snapshot[col] = val

    news_summaries = []
    news_df = results.get('news_df')
    sentiment_data = results.get('sentiment_data') or {}
    if isinstance(news_df, pd.DataFrame) and not news_df.empty:
        df = news_df.copy()
        if 'datetime' in df.columns:
            df = df.sort_values('datetime', ascending=False)
        for _, row in df.head(10).iterrows():
            title = str(row.get('title') or '')[:200]
            summary = str(row.get('description') or '')[:300]
            url = str(row.get('url') or '').strip()
            publisher = str(row.get('publisher') or '').strip()
            published_date = None
            score = None
            if 'datetime' in row and pd.notna(row['datetime']):
                date_key = row['datetime'].strftime('%Y-%m-%d')
                published_date = date_key
                if date_key in sentiment_data:
                    try:
                        score = float(sentiment_data[date_key])
                    except Exception:
                        score = None
            news_summaries.append({
                'title': title,
                'sentiment': None if score is None else round(score, 3),
                'summary': summary,
                'url': url,
                'publisher': publisher,
                'date': published_date
            })

    payload = {
        'ticker': results.get('ticker'),
        'timeframe_days': timeframe_days,
        'action': action.get('action_text'),
        'confidence': action.get('confidence'),
        'predicted_end_price': action.get('predicted_end_price'),
        'latest_price': latest_price,
        'last_date': last_date_str,
        'last_market_snapshot': last_snapshot,
        'news': news_summaries,
    }
    return payload


def generate_llm_rationale(results: Dict) -> str:
    cfg = Config()
    api_key = getattr(cfg, 'API_KEY', None)
    endpoint = getattr(cfg, 'ENDPOINT', None)
    model_name = getattr(cfg, 'MODEL', None)
    # if any api details are missing we fail fast and skip the llm call
    if not api_key or not endpoint or not model_name:
        return "LLM rationale unavailable: missing API settings in Config."

    inputs = _format_llm_inputs(results)
    # system message keeps the llm focused on concise financial reasoning
    sys_msg = (
        "You are a concise financial assistant. "
        "Explain in 2-3 sentences why the model recommends an action. "
        "Use: latest market snapshot, predicted end price, expected return magnitude, confidence, and any news summaries supporting the recommended action. "
        "Avoid hedging and avoid repeating raw numbers excessively; focus on key drivers."
    )

    # pre-compute an expected return so the llm does not have to derive it itself
    expected_return = None
    try:
        if inputs.get('latest_price') and inputs.get('predicted_end_price'):
            expected_return = (inputs['predicted_end_price'] - inputs['latest_price']) / inputs['latest_price']
    except Exception:
        expected_return = None

    # this payload is sent as a string in the user message to keep the api call simple
    user_payload = {
        'ticker': inputs.get('ticker'),
        'timeframe_days': inputs.get('timeframe_days'),
        'action': inputs.get('action'),
        'confidence': inputs.get('confidence'),
        'predicted_end_price': inputs.get('predicted_end_price'),
        'latest_price': inputs.get('latest_price'),
        'expected_return': None if expected_return is None else round(float(expected_return), 4),
        'last_date': inputs.get('last_date'),
        'last_market_snapshot': inputs.get('last_market_snapshot'),
        'news_items': inputs.get('news'),
    }

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": (
                "Create a short reason for the model's action based on this JSON. "
                "Emphasize the dominant drivers (trend, sentiment, magnitude, volatility), not all details.\n"
                "Format: a brief paragraph, then 'Citations:' followed by up to 3 bullets with [Title] (Publisher, Date). Do NOT include URLs.\n" +
                str(user_payload)
            )}
        ]
    }
    headers = {"Authorization": f"Bearer {api_key}"}

    # request the explanation from the llm; if anything goes wrong we degrade
    # gracefully and keep the rest of the app functional
    try:
        resp = requests.post(endpoint, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        return text or "No rationale generated."
    except Exception as e:
        return f"LLM rationale unavailable: {e}"



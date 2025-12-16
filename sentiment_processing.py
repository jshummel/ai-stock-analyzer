import pandas as pd
import numpy as np
import requests
from typing import List, Dict, Tuple
from datetime import datetime, timedelta
from config import Config


class SentimentProcessing:
    def __init__(self, config: Config):
        self.config = config
        
    # runs each headline through the llm sentiment endpoint and returns a score per story
    # scores are constrained to [-1, 1] so later steps can safely aggregate them
    def score_headlines_with_llm(self, headlines: List[str], ticker: str, industry: str = "") -> List[float]:
        scores = []
        
        for headline in headlines:
            try:
                prompt = self._create_sentiment_prompt(headline, ticker, industry)
                
                payload = {
                    "model": self.config.MODEL,
                    "messages": [
                        {"role": "system", "content": "You are a financial sentiment analysis expert."},
                        {"role": "user", "content": prompt}
                    ]
                }
                headers = {"Authorization": f"Bearer {self.config.API_KEY}"}
                
                response = requests.post(
                    self.config.ENDPOINT, 
                    json=payload, 
                    headers=headers, 
                    timeout=30
                )
                response.raise_for_status()
                data = response.json()
                
                raw_text = data["choices"][0]["message"]["content"].strip()
                
                try:
                    score = float(raw_text)
                    score = max(min(score, 1.0), -1.0)
                except ValueError:
                    score = 0.0
                
                scores.append(score)
                
            except Exception as e:
                print(f"[P2a] Error scoring headline: {e}")
                scores.append(0.0)
        
        return scores
    
    # builds a detailed but deterministic prompt so the llm focuses on price impact
    def _create_sentiment_prompt(self, headline: str, ticker: str, industry: str) -> str:
        context = f"Stock: {ticker}"
        if industry:
            context += f", Industry: {industry}"
        prompt = f"""Analyze the financial sentiment of this news about {context}. Consider how this news would likely impact investor confidence and stock price movement. Positive sentiment means good news that would typically drive stock price up (earnings beat, partnerships, growth, etc.). Negative sentiment means bad news that would typically drive stock price down (losses, scandals, competition, etc.). Output only a number from -1.0 to +1.0.

Headline: "{headline}"

Score:"""
        return prompt
    
    # main entry point for the sentiment pipeline: group raw news, score with llm,
    # then apply time decay so older news gradually fades out of the signal
    def process_news_sentiment(self, news_df: pd.DataFrame, ticker: str, industry: str = "", 
                             price_start_date: str = None, price_end_date: str = None) -> Dict:
        if news_df.empty:
            return {}
        daily_headlines, individual_stories, story_mapping = self._group_news_by_date(news_df)
        daily_raw_scores, story_scores = self._score_daily_headlines(
            daily_headlines, ticker, industry, individual_stories, story_mapping
        )
        daily_scores = self._apply_temporal_decay(daily_raw_scores, price_start_date, price_end_date)
        return {
            'daily_scores': daily_scores,
            'individual_stories': individual_stories,
            'story_scores': story_scores
        }
    
    # groups news by calendar date and builds a mapping from original rows
    # to compact story keys used throughout the app
    def _group_news_by_date(self, news_df: pd.DataFrame) -> Tuple:
        daily_headlines = {}
        individual_stories = {}
        story_mapping = {}
        
        for idx, row in news_df.iterrows():
            if pd.isna(row['datetime']):
                continue
                
            date = self._extract_date(row['datetime'])
            combined_text = self._combine_news_text(row)
            
            if combined_text.strip():
                date_str = date.strftime('%Y-%m-%d')
                daily_headlines.setdefault(date, []).append(combined_text)
                
                story_key = f"{date_str}_{len(daily_headlines[date]) - 1}"
                
                individual_stories[story_key] = {
                    'title': row.get('title', ''),
                    'description': row.get('description', ''),
                    'datetime': row['datetime'],
                    'url': row.get('url', ''),
                    'combined_text': combined_text,
                    'original_index': idx
                }
                
                story_mapping[story_key] = idx
        
        return daily_headlines, individual_stories, story_mapping
    
    # normalizes different datetime formats into a plain date object
    def _extract_date(self, datetime_obj) -> datetime.date:
        if hasattr(datetime_obj, 'date'):
            return datetime_obj.date()
        else:
            return pd.to_datetime(datetime_obj).date()
    
    # combines title, description, and summary into one string for the llm
    def _combine_news_text(self, row: pd.Series) -> str:
        return " | ".join(filter(None, [
            row.get('title', ''),
            row.get('description', ''),
            row.get('summary', '')
        ]))
    
    # runs sentiment scoring for each day's headlines, keeping both the daily average
    # and per-story scores for later display in streamlit
    def _score_daily_headlines(self, daily_headlines: Dict, ticker: str, industry: str,
                             individual_stories: Dict, story_mapping: Dict) -> Tuple:
        daily_raw_scores = {}
        story_scores = {}
        for date, headlines in daily_headlines.items():
            scores = self.score_headlines_with_llm(headlines, ticker, industry)
            if scores:
                average_score = np.mean(scores)
                daily_raw_scores[date.strftime('%Y-%m-%d')] = average_score
                for i, score in enumerate(scores):
                    story_key = f"{date.strftime('%Y-%m-%d')}_{i}"
                    if story_key in individual_stories:
                        story_scores[story_key] = score
        return daily_raw_scores, story_scores
    
    # smooths daily scores forward in time so the impact of big news events fades gradually
    # according to a configurable half life
    def _apply_temporal_decay(self, daily_raw_scores: Dict[str, float], price_start_date: str = None, price_end_date: str = None) -> Dict[str, float]:
        if not daily_raw_scores:
            return {}
        news_dates = sorted(daily_raw_scores.keys())
        start_date = datetime.strptime(news_dates[0], '%Y-%m-%d').date()
        end_date = datetime.strptime(news_dates[-1], '%Y-%m-%d').date()
        date_range = [(start_date + timedelta(days=i)).strftime('%Y-%m-%d') for i in range((end_date - start_date).days + 1)]
        decayed_sentiment = {}
        current_sentiment = 0.0
        for date_str in date_range:
            if date_str in daily_raw_scores:
                current_sentiment = self._override_sentiment(current_sentiment, daily_raw_scores[date_str])
            else:
                current_sentiment = self._apply_decay(current_sentiment)
            decayed_sentiment[date_str] = current_sentiment
        last_date = datetime.strptime(date_range[-1], '%Y-%m-%d').date()
        max_decay_days = self.config.SENTIMENT_HALF_LIFE_DAYS * 2
        for extra_day in range(1, max_decay_days + 1):
            if abs(current_sentiment) < 0.001:
                break
            current_date = last_date + timedelta(days=extra_day)
            current_sentiment = self._apply_decay(current_sentiment)
            decayed_sentiment[current_date.strftime('%Y-%m-%d')] = current_sentiment
        return decayed_sentiment
    
    # when fresh news exists for a day, override the running sentiment with the new value
    def _override_sentiment(self, current: float, new: float) -> float:
        return max(self.config.SENTIMENT_MIN_VALUE, min(self.config.SENTIMENT_MAX_VALUE, new))
    
    # decays the current sentiment toward zero using an exponential half life
    def _apply_decay(self, current: float) -> float:
        if abs(current) < 0.001:
            return 0.0
        decay_rate = np.log(2) / self.config.SENTIMENT_HALF_LIFE_DAYS
        decayed = current * np.exp(-decay_rate)
        if abs(decayed) < 0.001:
            return 0.0
        return decayed
    

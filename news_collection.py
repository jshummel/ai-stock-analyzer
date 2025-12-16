import pandas as pd
from typing import List
from datetime import datetime, timedelta


class NewsEventCollection:
    def __init__(self):
        pass
        
    # wraps the yfinance news endpoint and normalizes the raw response
    # into a clean dataframe used by downstream sentiment processing
    def collect_news(self, ticker: str, ticker_obj) -> pd.DataFrame:
        try:
            news_items = ticker_obj.get_news()
            if not news_items:
                return pd.DataFrame()
            
            rows = []
            for item in news_items:
                content = item.get('content', {})
                title = content.get('title', '')
                description = content.get('description', '')
                summary = content.get('summary', '')
                pub_date = content.get('pubDate', '')
                
                url = ''
                canonical_url = content.get('canonicalUrl', {})
                click_through_url = content.get('clickThroughUrl', {})
                
                if canonical_url.get('url'):
                    url = canonical_url['url']
                elif click_through_url.get('url'):
                    url = click_through_url['url']
                
                if title or description or summary:
                    item_datetime = None
                    if pub_date:
                        try:
                            item_datetime = pd.to_datetime(pub_date, utc=True)
                        except:
                            pass
                    
                    rows.append({
                        'datetime': item_datetime,
                        'title': title,
                        'description': description,
                        'summary': summary,
                        'publisher': content.get('publisher', ''),
                        'url': url,
                        'ticker': ticker
                    })
            
            news_df = pd.DataFrame(rows)
            if not news_df.empty:
                news_df = news_df.sort_values('datetime').reset_index(drop=True)
            
            return news_df
            
        except Exception as e:
            print(f"[P2] Error collecting news for {ticker}: {e}")
            return pd.DataFrame()

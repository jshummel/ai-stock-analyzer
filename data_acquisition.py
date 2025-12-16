import yfinance as yf
import pandas as pd
from typing import Dict, Tuple
from data_storage import TargetStockData


class StockDataAcquisition:
    def __init__(self, target_ticker: str):
        self.target_ticker = target_ticker
        self.target_data = TargetStockData(target_ticker)
        
        # this layer hides the details of talking to yfinance and assembling
        # the full data bundle used by the prediction engine
        
    def acquire_all_data(self, years: int = 2) -> Tuple[pd.DataFrame, Dict, pd.DataFrame, float]:
        print(f"[P1] Starting data acquisition for {self.target_ticker}...")
        target_df = self.target_data.fetch_data(years)
        target_info = self.target_data.info
        market_df = self.target_data.fetch_market_data(years)
        latest_price = getattr(self.target_data, 'latest_price', target_df['Close'].iloc[-1] if not target_df.empty else None)
        return target_df, target_info, market_df, latest_price
    

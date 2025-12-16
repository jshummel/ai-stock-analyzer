import pandas as pd
import yfinance as yf


class TargetStockData:
    def __init__(self, ticker: str):
        self.ticker = ticker
        self.data = None
        self.info = None
        
        # this class keeps all raw and enriched data for a single ticker in one place
        
    def fetch_data(self, years: int = 2) -> pd.DataFrame:
        ticker_obj = yf.Ticker(self.ticker)
        # pull daily ohlcv history from yfinance for the requested lookback window
        self.data = ticker_obj.history(period=f"{years}y", interval="1d")
        if self.data.empty:
            raise ValueError(f"No data found for ticker {self.ticker}")
        try:
            # basic company info is cached so feature engineering and streamlit
            # can reuse sector, industry, and latest market price
            self.info = ticker_obj.info
            if 'regularMarketPrice' in self.info and self.info['regularMarketPrice']:
                self.latest_price = self.info['regularMarketPrice']
            elif 'currentPrice' in self.info and self.info['currentPrice']:
                self.latest_price = self.info['currentPrice']
            else:
                self.latest_price = self.data['Close'].iloc[-1] if not self.data.empty else None
            
            # if the live quote meaningfully differs from the last bar, patch
            # the final row so models train on something closer to reality
            if self.latest_price is not None and not self.data.empty:
                last_close = self.data['Close'].iloc[-1]
                if abs(self.latest_price - last_close) / last_close > 0.001:
                    self.data.loc[self.data.index[-1], 'Close'] = self.latest_price
                    if 'High' in self.data.columns:
                        self.data.loc[self.data.index[-1], 'High'] = max(
                            self.data.loc[self.data.index[-1], 'High'], 
                            self.latest_price
                        )
                    if 'Low' in self.data.columns:
                        self.data.loc[self.data.index[-1], 'Low'] = min(
                            self.data.loc[self.data.index[-1], 'Low'], 
                            self.latest_price
                        )
        except Exception as e:
            self.info = {}
            self.latest_price = self.data['Close'].iloc[-1] if not self.data.empty else None
        return self.data
    
    # fetches a matching history window for spy so the prediction engine can
    # compare the target against the overall market
    def fetch_market_data(self, years: int = 2) -> pd.DataFrame:
        spy = yf.Ticker("SPY")
        market_data = spy.history(period=f"{years}y", interval="1d")
        return market_data[['Close']] if not market_data.empty else pd.DataFrame()


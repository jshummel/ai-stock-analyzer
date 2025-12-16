# Stock Prediction Analyzer - Final Project

# CSCE 4201.501

Stock analysis tool that predicts future prices using machine learning models trained on historical data and optional news sentiment analysis.

## Features

- Historical price data acquisition from Yahoo Finance
- News collection and sentiment analysis via LLM API
- Price prediction using GradientBoostingRegressor and RandomForestClassifier
- Interactive Streamlit dashboard with charts and predictions
- LLM-generated rationale for predictions

## Project Structure

- **`config.py`** - Configuration settings (API endpoints, model parameters, thresholds)
- **`data_acquisition.py`** - StockDataAcquisition wrapper for data collection
- **`data_storage.py`** - Data fetching from Yahoo Finance (TargetStockData class)
- **`news_collection.py`** - News article collection from Yahoo Finance
- **`prediction_engine.py`** - Feature engineering, model training, and prediction
- **`rationale_generation.py`** - LLM-based explanation generation for predictions
- **`sentiment_processing.py`** - Sentiment analysis using LLM API
- **`streamlit_app.py`** - Web interface

## Installation

1. Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

On Linux/Mac:

```bash
venv/bin/activate
```

2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

3. Configure LLM API (optional, for news sentiment analysis):
   - Edit `config.py` and set `API_KEY`, `MODEL`, and `ENDPOINT` to match your LLM API
   - The API should accept OpenAI-compatible chat completion requests

## Usage

Run the Streamlit dashboard:

```bash
streamlit run streamlit_app.py
```

Enter a stock ticker, select prediction timeframe (7/14/30 days), and optionally enable news analysis.

## News Analysis

News analysis can be enabled/disabled in the dashboard sidebar.

### When Enabled

- Collects recent news articles from Yahoo Finance
- Scores sentiment using LLM API (per headline, -1.0 to +1.0)
- Applies temporal decay (half-life: 5 days) to create daily sentiment series
- Generates 6 sentiment features: `sentiment`, `sentiment_synthetic`, `sentiment_smoothed`, `sentiment_momentum`, `sentiment_volatility`, `sentiment_price_corr`
- Displays sentiment charts and news stories with scores
- Requires LLM API configured in `config.py`

### When Disabled

- Skips news collection and sentiment processing
- All sentiment features set to zero
- Uses only technical indicators and price data
- Faster execution, no LLM API required

## Architecture

Data flow:

1. **Data Acquisition** - Fetches 5 years of historical OHLCV data for target stock and SPY market data
2. **News Collection** - Gathers news articles from Yahoo Finance (if enabled)
3. **Sentiment Processing** - Scores headlines with LLM, applies temporal decay, generates sentiment features
4. **Feature Engineering** - Creates technical indicators, sentiment features, fundamental features, market features
5. **Model Training** - Trains GradientBoostingRegressor (returns) and RandomForestClassifier (buy/hold/sell) on 80/20 train/test split
6. **Prediction** - Iteratively predicts next N days, rolling forward predictions with decayed sentiment
7. **Visualization** - Displays price chart, predictions, action recommendations, news, and sentiment analysis

## Configuration

Edit the `Config` class in `config.py`:

- `API_KEY` - API key for your LLM service
- `MODEL` - Model name/identifier for your LLM API
- `ENDPOINT` - API endpoint URL (must support OpenAI-compatible chat completions)
- `DEFAULT_HISTORY_YEARS` - Years of historical data (default: 5)
- `DEFAULT_PREDICTION_DAYS` - Prediction horizon (default: 7)
- `PRICE_MOVE_THRESHOLD` - Threshold for buy/sell classification (default: 0.01)
- `SENTIMENT_HALF_LIFE_DAYS` - Sentiment decay half-life (default: 5)
- `RANDOM_STATE` - Random seed for reproducibility (default: 42)

## Requirements

- Python 3.8+
- Internet connection for Yahoo Finance data
- Dependencies listed in `requirements.txt`
- LLM API access (optional, only needed for news sentiment analysis)

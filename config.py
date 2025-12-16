class Config:
    MODEL = "qwen3-4b-instruct-2507"
    ENDPOINT = "http://192.168.1.87:1234/v1/chat/completions"
    API_KEY = "lm-studio"
    # default history window used across data acquisition and feature engineering
    DEFAULT_HISTORY_YEARS = 5
    # default horizon for forward price predictions when ui does not override it
    DEFAULT_PREDICTION_DAYS = 7
    # minimum absolute move needed before classifying as buy or sell instead of hold
    PRICE_MOVE_THRESHOLD = 0.01
    # random seed so training is reproducible across runs
    RANDOM_STATE = 42
    # controls how quickly sentiment decays back toward neutral over time
    SENTIMENT_HALF_LIFE_DAYS = 5
    SENTIMENT_MAX_VALUE = 1.0
    SENTIMENT_MIN_VALUE = -1.0
    # core price and volume features that exist even without any sentiment data
    BASE_FEATURES = [
        'return_1d', 'ma_20', 'vol_20', 'distance_from_ma_20',
        'volume_ratio', 'rsi'
    ]
    # extended features that describe news tone and its relationship to price
    SENTIMENT_FEATURES = [
        'sentiment', 'sentiment_synthetic', 'sentiment_smoothed',
        'sentiment_momentum', 'sentiment_volatility', 'sentiment_price_corr'
    ]
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple
from config import Config


class AIPredictionEngine:
    FUNDAMENTAL_COLS = ['pe_ratio', 'revenue_growth', 'fundamental_health_score']
    
    def __init__(self, config: Config):
        self.config = config
        self.regressor = None
        self.classifier = None
        self.scaler = StandardScaler()
        
        # this engine wraps all feature engineering, model training, and forecasting
        # so streamlit only has to call a few high level methods
        
    # Training data layout (matrix):
    # X-axis (columns):
    #   return_1d | vol_20 | ma_20 | distance_from_ma_20 | market_return_1d | volume_ratio | rsi |
    #   sentiment | sentiment_synthetic | sentiment_smoothed | sentiment_momentum | sentiment_volatility |
    #   sentiment_price_corr | price_zscore_60 | pe_ratio | revenue_growth | fundamental_health_score
    # Y-axis (rows):
    #   chronological dates from earliest available date → most recent date
    # Targets added as extra columns for training/evaluation:
    #   target_next_close | target_next_return | target_action
    # Note: actual feature set is derived from available numeric columns at runtime via _get_feature_columns.
    # build_features runs the full feature-engineering pipeline so training and prediction
    # always see the same set of numeric inputs
    def build_features(self, price_df: pd.DataFrame, sentiment_data: Dict, target_info: Dict = None, market_df: pd.DataFrame = None) -> pd.DataFrame:
        df = price_df.copy()
        self._add_price_features(df)
        self._add_market_feature(df, market_df)
        self._add_volume_features(df)
        self._add_sentiment_features(df, sentiment_data, target_info)
        self._add_technical_indicators(df)
        self._add_regime_features(df)
        self._add_fundamental_features(df, target_info)
        self._add_target_variables(df, target_info)
        
        for col in self.FUNDAMENTAL_COLS:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else 0.0)
        
        return df.dropna()

    # adds a simple daily market return series (from spy) to align target stock with broad market moves
    def _add_market_feature(self, df: pd.DataFrame, market_df: pd.DataFrame):
        if market_df is None or market_df.empty or 'Close' not in market_df:
            df['market_return_1d'] = 0.0
            return

        market_copy = market_df.copy()
        market_copy['market_return_1d'] = market_copy['Close'].pct_change()

        aligned = market_copy['market_return_1d'].reindex(df.index, method='ffill')
        df['market_return_1d'] = aligned.fillna(0.0)
    
    # adds basic price-based features that capture trend, volatility, and distance from trend
    def _add_price_features(self, df: pd.DataFrame):
        df['return_1d'] = df['Close'].pct_change()
        df['vol_20'] = df['return_1d'].rolling(window=20).std()
        df['ma_20'] = df['Close'].rolling(window=20).mean()
        df['distance_from_ma_20'] = (df['Close'] - df['ma_20']) / (df['ma_20'] + 1e-6)
    
    # volume_ratio compares today's volume to a short moving average to detect unusual activity
    def _add_volume_features(self, df: pd.DataFrame):
        df['volume_ma_5'] = df['Volume'].rolling(window=5).mean()
        df['volume_ratio'] = df['Volume'] / (df['volume_ma_5'] + 1e-6)
    
    # sentiment features mix real llm scores with synthetic fallbacks so the model
    # still has a signal even on days without news
    def _add_sentiment_features(self, df: pd.DataFrame, sentiment_data: Dict, target_info: Dict = None):
        if sentiment_data is None or not sentiment_data:
            df['sentiment'] = 0.0
        else:
            sentiment_values = self._convert_sentiment_to_series(df, sentiment_data)
            df['sentiment'] = sentiment_values
        
        df['sentiment_synthetic'] = self._generate_synthetic_sentiment(df, df['sentiment'].tolist(), target_info)
        df['sentiment'] = df['sentiment'].fillna(df['sentiment_synthetic'])
        df['sentiment_smoothed'] = df['sentiment'].rolling(window=5, min_periods=1).mean()
        df['sentiment_momentum'] = df['sentiment'].diff()
        df['sentiment_volatility'] = df['sentiment'].rolling(window=5, min_periods=1).std().fillna(0.0)
        df['sentiment_price_corr'] = df['sentiment'].rolling(window=10, min_periods=1).corr(df['return_1d']).fillna(0.0)
    
    # converts whatever sentiment container we got (dict or series) into a date-aligned series
    def _convert_sentiment_to_series(self, df: pd.DataFrame, sentiment_data: Dict) -> pd.Series:
        if isinstance(sentiment_data, dict):
            return pd.Series([sentiment_data.get(date.strftime('%Y-%m-%d'), np.nan) for date in df.index], index=df.index)
        else:
            aligned = sentiment_data.reindex(df.index, method='ffill')
            return aligned.fillna(np.nan)
    
    # when sentiment is missing or zero, infer a rough sentiment score from price jumps
    # so days with big moves still carry a directional signal
    def _generate_synthetic_sentiment(self, df: pd.DataFrame, sentiment_values: List[float], target_info: Dict = None) -> pd.Series:
        synthetic = []
        threshold = 0.05
        
        for i, sentiment_val in enumerate(sentiment_values):
            if not pd.isna(sentiment_val) and sentiment_val != 0:
                synthetic.append(sentiment_val)
            else:
                if i > 0 and 'Close' in df.columns:
                    price_change = (df['Close'].iloc[i] - df['Close'].iloc[i-1]) / df['Close'].iloc[i-1]
                    if abs(price_change) > threshold:
                        sentiment = np.clip(price_change / threshold, -1.0, 1.0)
                        synthetic.append(sentiment)
                    else:
                        synthetic.append(0.0)
                else:
                    synthetic.append(0.0)
        
        return pd.Series(synthetic, index=df.index)
    
    # technical indicators are kept minimal here (rsi) to stay light but informative
    def _add_technical_indicators(self, df: pd.DataFrame):
        df['rsi'] = self._calculate_rsi(df['Close'])
    
    # classic rsi calculation on closing prices
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / (loss + 1e-6)
        return 100 - (100 / (1 + rs))
    
    # price_zscore_60 describes where price sits versus its 60 day range (overbought / oversold feel)
    def _add_regime_features(self, df: pd.DataFrame):
        df['price_zscore_60'] = (df['Close'] - df['Close'].rolling(60).mean()) / (df['Close'].rolling(60).std() + 1e-6)
    
    # pulls in slow moving fundamentals so the model sees more than just recent price action
    def _add_fundamental_features(self, df: pd.DataFrame, target_info: Dict = None):
        if target_info is None:
            df['pe_ratio'] = np.nan
            df['revenue_growth'] = np.nan
            df['fundamental_health_score'] = 0.5
            return
        
        df['pe_ratio'] = target_info.get('trailingPE', np.nan)
        df['revenue_growth'] = target_info.get('revenueGrowth', np.nan)
        
        roe = target_info.get('returnOnEquity', np.nan)
        if pd.isna(roe):
            df['fundamental_health_score'] = 0.5
        else:
            normalized_roe = min(roe / 20.0, 1.0) if not pd.isna(roe) else 0.5
            normalized_revenue = min(max(df['revenue_growth'].iloc[0] / 15.0, 0), 1.0) if not pd.isna(df['revenue_growth'].iloc[0]) else 0.5
            df['fundamental_health_score'] = (normalized_roe + normalized_revenue) / 2.0
    
    # defines the regression (next day return) and classification (buy/hold/sell) targets
    def _add_target_variables(self, df: pd.DataFrame, target_info: Dict = None):
        df['target_next_close'] = df['Close'].shift(-1)
        df['target_next_return'] = (df['target_next_close'] - df['Close']) / df['Close']
        
        threshold = self.config.PRICE_MOVE_THRESHOLD
        df['target_action'] = df['target_next_return'].apply(
            lambda x: 1 if x > threshold else (-1 if x < -threshold else 0) if not pd.isna(x) else np.nan
        )
    
    # train_models handles the full workflow: pick columns, split, scale, fit, and summarize results
    def train_models(self, features_df: pd.DataFrame) -> Dict:
        print("[P3] Training AI prediction models...")
        feature_cols = self._get_feature_columns(features_df)
        X, y_reg, y_clf = self._prepare_training_data(features_df, feature_cols)
        X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = self._split_data(X, y_reg, y_clf)
        X_train_scaled, X_test_scaled = self._scale_features(X_train, X_test)
        self._train_both_models(X_train_scaled, y_reg_train, y_clf_train)
        rmse, accuracy = self._evaluate_models(X_test_scaled, y_reg_test, y_clf_test)
        self._display_training_stats(y_reg_train, X_train, features_df)
        feature_importance = self._display_feature_importance(feature_cols)
        print(f"[P3] Model training complete - RMSE: {rmse:.4f}, Accuracy: {accuracy:.4f}")
        return {
            'rmse': rmse,
            'accuracy': accuracy,
            'feature_importance': feature_importance
        }
    
    # selects only numeric feature columns, excluding raw prices and target columns
    def _get_feature_columns(self, features_df: pd.DataFrame) -> List[str]:
        exclude = ['target_next_close', 'target_next_return', 'target_action', 'Open', 'High', 'Low', 'Close', 'Volume']
        feature_cols = [col for col in features_df.columns 
                      if col not in exclude and features_df[col].dtype in [np.float64, np.int64, np.float32, np.int32]]
        return feature_cols
    
    # fills any remaining gaps in key features and returns the matrices used for training
    def _prepare_training_data(self, features_df: pd.DataFrame, feature_cols: List[str]) -> Tuple:
        for col in feature_cols:
            if col not in features_df.columns:
                features_df[col] = 0.0
            elif col in self.FUNDAMENTAL_COLS:
                features_df[col] = features_df[col].fillna(features_df[col].median() if features_df[col].notna().any() else 0.0)
        
        X = features_df[feature_cols]
        y_reg = features_df['target_next_return']
        y_clf = features_df['target_action']
        return X, y_reg, y_clf
    
    # uses a simple chronological 80/20 split so the test set is always later in time
    def _split_data(self, X: pd.DataFrame, y_reg: pd.Series, y_clf: pd.Series) -> Tuple:
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_reg_train, y_reg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
        y_clf_train, y_clf_test = y_clf.iloc[:split_idx], y_clf.iloc[split_idx:]
        print(f"[P3] Train-test split: {len(X_train)} train samples, {len(X_test)} test samples")
        return X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test
    
    # standardizes features to zero mean / unit variance so the gradient model behaves well
    def _scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple:
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled
    
    # trains a gradient boosting regressor for price path and a random forest classifier for actions
    def _train_both_models(self, X_train_scaled: np.ndarray, y_reg_train: pd.Series, y_clf_train: pd.Series):
        self.regressor = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=4, subsample=0.8,
            min_samples_split=10, min_samples_leaf=5, random_state=self.config.RANDOM_STATE
        )
        self.classifier = RandomForestClassifier(
            n_estimators=100, max_depth=6, min_samples_split=5, min_samples_leaf=2,
            class_weight='balanced', random_state=self.config.RANDOM_STATE
        )
        self.regressor.fit(X_train_scaled, y_reg_train)
        self.classifier.fit(X_train_scaled, y_clf_train)
    
    # evaluates both models on the held out test slice and reports basic metrics
    def _evaluate_models(self, X_test_scaled: np.ndarray, y_reg_test: pd.Series, y_clf_test: pd.Series) -> Tuple:
        reg_pred = self.regressor.predict(X_test_scaled)
        clf_pred = self.classifier.predict(X_test_scaled)
        rmse = np.sqrt(mean_squared_error(y_reg_test, reg_pred))
        accuracy = accuracy_score(y_clf_test, clf_pred)
        return rmse, accuracy
    
    # prints a quick sanity check about training targets and the most recent actual price
    def _display_training_stats(self, y_reg_train: pd.Series, X_train: pd.DataFrame, features_df: pd.DataFrame):
        print(f"[P3] Training data stats:")
        print(f"  Target return range: {y_reg_train.min():.4f} - {y_reg_train.max():.4f}")
        print(f"  Target return mean: {y_reg_train.mean():.4f}")
        print(f"  Positive returns: {(y_reg_train > 0).sum()}/{len(y_reg_train)} ({(y_reg_train > 0).mean()*100:.1f}%)")
        print(f"  Latest actual price: ${features_df['Close'].iloc[-1]:.2f}")
    
    # logs which engineered features the regressor relied on the most, including sentiment share
    def _display_feature_importance(self, feature_cols: List[str]) -> Dict:
        if hasattr(self.regressor, 'feature_importances_'):
            feature_importance = dict(zip(feature_cols, self.regressor.feature_importances_))
            print(f"\n[P3] Top 10 Most Important Features:")
            print("=" * 50)
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            for i, (feature, importance) in enumerate(sorted_features[:10]):
                print(f"  {i+1:2d}. {feature:<30} {importance:.4f}")
            print("=" * 50)
            
            sentiment_importance = [(col, feature_importance.get(col, 0)) for col in feature_cols if 'sentiment' in col.lower()]
            if sentiment_importance:
                total_sentiment = sum(imp for _, imp in sentiment_importance)
                total_importance = sum(feature_importance.values())
                sentiment_pct = (total_sentiment / total_importance) * 100 if total_importance > 0 else 0
                print(f"[P3] Sentiment features: {len(sentiment_importance)} ({sentiment_pct:.1f}% importance)")
            
            return feature_importance
        else:
            print(f"\n[P3] Feature importance not available")
            return {}
    
    # predict rolls the trained models forward over a chosen horizon and aggregates everything
    # into a single dict used by streamlit
    def predict(self, features_df: pd.DataFrame, days_ahead: int = 1, latest_price: float = None) -> Dict:
        if self.regressor is None or self.classifier is None:
            raise ValueError("Models not trained yet")
        feature_cols = self._get_feature_columns(features_df)
        current_data = features_df.copy()
        
        actual_latest_price = latest_price if latest_price is not None else features_df['Close'].iloc[-1]
        if latest_price is not None and not current_data.empty:
            last_close = current_data['Close'].iloc[-1]
            price_diff_pct = abs(latest_price - last_close) / last_close if last_close > 0 else 0
            if price_diff_pct > 0.001:
                print(f"[P3] Updating last Close price from ${last_close:.2f} to ${latest_price:.2f}")
                current_data.loc[current_data.index[-1], 'Close'] = latest_price
                if 'return_1d' in current_data.columns and len(current_data) > 1:
                    prev_close = current_data['Close'].iloc[-2]
                    new_return = (latest_price - prev_close) / prev_close if prev_close > 0 else 0
                    current_data.loc[current_data.index[-1], 'return_1d'] = new_return
        
        predictions = []
        final_day_confidence = 0.5
        for day in range(days_ahead):
            pred_result, pred_confidence = self._predict_single_day(current_data, feature_cols, day)
            predictions.append(pred_result)
            if day == days_ahead - 1:
                final_day_confidence = pred_confidence
            if day < days_ahead - 1:
                current_data = self._update_data_for_next_day(current_data, pred_result)
        
        timeframe_action = self._calculate_timeframe_action(
            actual_latest_price, predictions, days_ahead, final_day_confidence
        )
        
        return {
            'predictions': predictions,
            'latest_price': actual_latest_price,
            'feature_vector': current_data[feature_cols].iloc[-1].to_dict(),
            'timeframe_action': timeframe_action,
            'timeframe_days': days_ahead
        }
    
    # _predict_single_day predicts one step ahead using current features, then adjusts the
    # raw prediction using confidence, volatility, and simple decay for longer horizons
    def _predict_single_day(self, current_data: pd.DataFrame, feature_cols: List[str], day: int) -> Tuple[Dict, float]:
        latest_features = current_data[feature_cols].iloc[-1:].copy()
        latest_features_scaled = self.scaler.transform(latest_features)
        pred_return = self.regressor.predict(latest_features_scaled)[0]
        classifier_pred = self.classifier.predict(latest_features_scaled)[0]
        
        probas = self.classifier.predict_proba(latest_features_scaled)[0]
        pred_confidence = np.max(probas)
        
        if day > 0:
            mean_return = current_data['return_1d'].tail(60).mean() if len(current_data) >= 60 else 0.0
            blend_factor = max(0.7, 1.0 - (day * 0.05))
            pred_return = blend_factor * pred_return + (1 - blend_factor) * mean_return
        
        vol_20 = current_data['vol_20'].iloc[-1] if 'vol_20' in current_data.columns else 0.02
        if not pd.isna(vol_20) and vol_20 > 0:
            scale = np.clip(vol_20 / 0.05, 0.5, 1.0)
        else:
            scale = 1.0
        
        pred_return = pred_return * (pred_confidence ** (1.5 * scale))
        
        current_price = current_data['Close'].iloc[-1]
        pred_close = current_price * (1 + pred_return)
        return {
            'day': day + 1,
            'predicted_close': pred_close,
            'predicted_action': classifier_pred,
            'action_text': {1: "BUY", 0: "HOLD", -1: "SELL"}[classifier_pred]
        }, pred_confidence
    
    # after each prediction we synthesize the next day's row so subsequent forecasts have
    # realistic-looking inputs (price, rsi, sentiment, etc.)
    def _update_data_for_next_day(self, current_data: pd.DataFrame, pred_result: Dict) -> pd.DataFrame:
        last_row = current_data.iloc[-1]
        last_close = current_data['Close'].iloc[-1]
        last_index = current_data.index[-1]
        pred_close = pred_result['predicted_close']
        
        new_row = current_data.iloc[-1:].copy()
        new_row.index = [last_index + pd.Timedelta(days=1)]
        
        new_row['Close'] = pred_close
        new_row['Open'] = pred_close
        new_row['High'] = pred_close * 1.01
        new_row['Low'] = pred_close * 0.99
        new_row['return_1d'] = (pred_close - last_close) / last_close
        
        new_row['vol_20'] = last_row['vol_20']
        new_row['ma_20'] = last_row['ma_20']
        new_row['distance_from_ma_20'] = (pred_close - new_row['ma_20'].iloc[0]) / (new_row['ma_20'].iloc[0] + 1e-6)
        new_row['volume_ratio'] = last_row['volume_ratio']
        new_row['rsi'] = last_row['rsi']
        
        if 'sentiment' in current_data.columns:
            current_sentiment = last_row['sentiment']
            decay_rate = np.log(2) / self.config.SENTIMENT_HALF_LIFE_DAYS
            decayed_sentiment = current_sentiment * np.exp(-decay_rate)
            if abs(decayed_sentiment) < 0.001:
                decayed_sentiment = 0.0
            new_row['sentiment'] = np.clip(decayed_sentiment, -1.0, 1.0)
            new_row['sentiment_synthetic'] = new_row['sentiment']
            if len(current_data) > 0:
                sentiment_series = pd.concat([current_data['sentiment'], new_row['sentiment']])
                new_row['sentiment_smoothed'] = sentiment_series.rolling(5).mean().iloc[-1]
                new_row['sentiment_momentum'] = new_row['sentiment'].iloc[0] - current_data['sentiment'].iloc[-1]
                new_row['sentiment_volatility'] = sentiment_series.rolling(5).std().iloc[-1] if len(sentiment_series) >= 5 else 0.0
                new_row['sentiment_price_corr'] = last_row.get('sentiment_price_corr', 0.0)
        
        new_row['price_zscore_60'] = last_row.get('price_zscore_60', 0.0)
        
        for col in self.FUNDAMENTAL_COLS:
            if col in current_data.columns:
                new_row[col] = last_row[col]
        
        return pd.concat([current_data, new_row])
    
    # collapses the full prediction path into a single buy/hold/sell recommendation
    # based on net return and the final day confidence
    def _calculate_timeframe_action(self, current_price: float, predictions: List[Dict], days_ahead: int, final_day_confidence: float) -> Dict:
        if not predictions:
            return {
                'action': 0,
                'action_text': 'HOLD',
                'total_return': 0.0,
                'predicted_end_price': current_price,
                'confidence': 0.5
            }
        
        predicted_end_price = predictions[-1]['predicted_close']
        total_return = (predicted_end_price - current_price) / current_price if current_price > 0 else 0.0
        
        threshold = self.config.PRICE_MOVE_THRESHOLD
        if total_return > threshold:
            action = 1
            action_text = "BUY"
        elif total_return < -threshold:
            action = -1
            action_text = "SELL"
        else:
            action = 0
            action_text = "HOLD"
        
        combined_confidence = final_day_confidence
        
        return {
            'action': action,
            'action_text': action_text,
            'total_return': total_return,
            'predicted_end_price': predicted_end_price,
            'confidence': combined_confidence,
            'current_price': current_price
        }

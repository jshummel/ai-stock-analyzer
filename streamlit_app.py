import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
import os
import re
import requests

# Add the parent directory to the path so we can import our custom modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'back'))

# Import all our custom modules that handle different parts of the analysis
from config import Config
from data_acquisition import StockDataAcquisition
from news_collection import NewsEventCollection
from sentiment_processing import SentimentProcessing
from prediction_engine import AIPredictionEngine
from rationale_generation import generate_llm_rationale

# Main page title with team contributors
st.title("Stock Prediction Overview")
st.write("Team 20 Prototype by Gavin Fouts, Jeff Hummel and Adriane Guzman")


# Sidebar section where users can insert and change(clickbox) what they want to run analysis' for 
st.sidebar.header("Stock Analysis Configuration")
# Let users enter the stock ticker they want to analyze
ticker = st.sidebar.text_input(
    "Enter Stock Ticker",
    value="",
    placeholder="(e.g., NVDA)"
)

# This adds visual enhancements with colored info boxes/formatted text
st.markdown(
    """
    <style>
    .sidebar-info-box {
        background-color: rgba(49, 130, 206, 0.18);
        border: 1px solid rgba(49, 130, 206, 0.35);
        padding: 0.8rem;
        border-radius: 10px;
        text-align: center;
        color: #ffffff;
        font-size: 0.92rem;
        line-height: 1.4;
        margin-bottom: 1rem;
    }
    .sidebar-info-box strong {
        font-weight: 700;
        display: block;
        margin-bottom: 0.2rem;
    }
    .overview-meta {
        font-size: 0.95rem;
        color: #f5f5f5;
        margin-bottom: 0.25rem;
    }
    .overview-meta strong {
        color: #ffffff;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True
)


def format_llm_output(text: str) -> str:
    if not isinstance(text, str):
        return text
    # Escape underscores so they don't get interpreted as markdown formatting (md)
    formatted = text.replace('_', r'\_')
    # Add spaces between numbers and letters - regex 
    formatted = re.sub(r'(?<=\d)(?=[A-Za-z])', ' ', formatted)
    # Vice versa, adds spaces between letters and numbers - regex
    formatted = re.sub(r'(?<=[A-Za-z])(?=\d)', ' ', formatted)
    return formatted

# Set up the analysis parameters section in the sidebar
st.sidebar.header("Analysis Parameters")
st.sidebar.markdown(
    "<div class='sidebar-info-box'><strong>Training Data</strong>Last 5 years of historical data</div>",
    unsafe_allow_html=True
)

# Let users choose how far into the future they want predictions (7, 14, or 30 days)
prediction_timeframe = st.sidebar.selectbox(
    "Prediction Timeframe", 
    options=["7 days", "14 days", "30 days"],
    index=0,
    help="How far into the future to predict"
)

# Extract just the number from the selected timeframe (whichever value they choose for future prediction, just splits off)
prediction_days = int(prediction_timeframe.split()[0])

# Toggle switches for optional features
# News analysis can be turned off if users just want price predictions
news_enabled = st.sidebar.checkbox("Enable News & Sentiment Analysis", value=True)
rationale_enabled = st.sidebar.checkbox("Enable AI Rationale", value=True)

# Two buttons. One for analysis, one to clear the previous run
button_col1, button_col2 = st.sidebar.columns(2, gap="small")
with button_col1:
    run_analysis = st.button("Run", type="primary", use_container_width=True)
with button_col2:
    clear_analysis = st.button("Clear", help="Clear current analysis results", use_container_width=True)

@st.cache_data
def initialize_analysis_components():
    """
    Initializes the configuration object. We use Streamlit's cache so this
    only runs once and doesn't reload the config every time the page refreshes.
    This makes the app faster.
    """
    config = Config()
    return config

# Removes stored results and refreshes the page if "Clear" button pressed
if clear_analysis:
    if 'analysis_results' in st.session_state:
        del st.session_state['analysis_results']
    st.rerun()





# Analysis after user enters the stock ticker symbol and presses run. AI work

if run_analysis:
    # User validation for if user actually entered a stock ticker symbol
    if not ticker.strip():
        st.warning("Please enter a stock ticker before running the analysis (e.g., NVDA).")
        st.stop()
    
    # Show a loading spinner while results are obtained
    with st.spinner(f"Running comprehensive analysis for {ticker}..."):
        try:
            # Initialize configuration
            config = initialize_analysis_components()
            
            # Get historical stock data
            # This fetches the last 5 years of price data, volume, and company info
            acquisition = StockDataAcquisition(ticker)
            target_df, target_info, market_df, latest_price = acquisition.acquire_all_data(config.DEFAULT_HISTORY_YEARS)
            
            # Collect news articles (if user enabled it)
            # We start with empty sentiment data and news, then fill them if news is enabled
            sentiment_data = None
            news_df = pd.DataFrame()
            if news_enabled:
                news_collector = NewsEventCollection()
                ticker_obj = yf.Ticker(ticker)
                news_df = news_collector.collect_news(ticker, ticker_obj)
            
            # Process sentiment from news articles
            # If news is found for ticker, we analyze the sentiment of each article and aggregate it
            if not news_df.empty:
                sentiment_processor = SentimentProcessing(config)
                price_start_date = target_df.index[0].strftime('%Y-%m-%d')
                price_end_date = target_df.index[-1].strftime('%Y-%m-%d')
                sentiment_result = sentiment_processor.process_news_sentiment(
                    news_df, ticker, 
                    target_info.get('industry', ''), 
                    price_start_date, price_end_date
                )
                # Extract the different parts of the sentiment analysis
                sentiment_data = sentiment_result.get('daily_scores', {}) if isinstance(sentiment_result, dict) else sentiment_result
                individual_stories = sentiment_result.get('individual_stories', {}) if isinstance(sentiment_result, dict) else {}
                story_scores = sentiment_result.get('story_scores', {}) if isinstance(sentiment_result, dict) else {}
            
            # Update the latest price if we got a more recent one. This is for if we get old data
            if latest_price is not None and not target_df.empty:
                last_close = target_df['Close'].iloc[-1]
                # Only update if there's a meaningful difference (more than 0.1%)
                if abs(latest_price - last_close) / last_close > 0.001:
                    target_df.loc[target_df.index[-1], 'Close'] = latest_price
                    # Also update High and Low if the latest price is outside those bounds
                    if 'High' in target_df.columns:
                        target_df.loc[target_df.index[-1], 'High'] = max(
                            target_df.loc[target_df.index[-1], 'High'], 
                            latest_price
                        )
                    if 'Low' in target_df.columns:
                        target_df.loc[target_df.index[-1], 'Low'] = min(
                            target_df.loc[target_df.index[-1], 'Low'], 
                            latest_price
                        )
            
            # This is where we create all the indicators and prepare data for Machine Learning
            prediction_engine = AIPredictionEngine(config)
            features_df = prediction_engine.build_features(target_df, sentiment_data, target_info, market_df)
            
            # Train the models on historical data
            # The models learn patterns from the past 5 years
            model_metrics = prediction_engine.train_models(features_df)

            # This is where we actually predict what the stock price will be
            predictions_result = prediction_engine.predict(features_df, prediction_days, latest_price=latest_price)
            actual_latest_price = latest_price if latest_price is not None else predictions_result['latest_price']
            
            # Store all the results in session state so we can display them
            st.session_state['analysis_results'] = {
                'ticker': ticker,
                'target_df': target_df,
                'target_info': target_info,
                'news_df': news_df,
                'sentiment_data': sentiment_data,
                'individual_stories': individual_stories if 'individual_stories' in locals() else {},
                'story_scores': story_scores if 'story_scores' in locals() else {},
                'predictions': predictions_result['predictions'],
                'timeframe_action': predictions_result.get('timeframe_action'),
                'timeframe_days': predictions_result.get('timeframe_days', prediction_days),
                'model_metrics': model_metrics,
                'latest_price': actual_latest_price,
                'news_enabled': news_enabled,
                'rationale_enabled': rationale_enabled
            }
            st.session_state['analysis_timestamp'] = datetime.now()
            
        except Exception as e:
            # If anything goes wrong, show the error to the user
            st.error(f"Error during analysis: {e}")
            st.stop()


# After the analysis runs, we display the results. If no analysis has been run yet,
# we show a welcome message. Otherwise, we show all the charts, predictions, and data.

if 'analysis_results' not in st.session_state:
    display_ticker = ticker.strip().upper() if ticker.strip() else "a ticker"
    st.markdown("""
    ## Welcome to the Stock Prediction Analyzer!
    
    This tool provides comprehensive AI-powered stock analysis including:
    
    - **Historical Data Analysis**: Last 5 years of price and volume data
    - **AI Predictions**: Machine learning models trained on technical indicators
    - **News Sentiment Analysis**: Optional news sentiment integration
    
    ### How to Use:
    1. **Enter a stock ticker** (e.g., NVDA, AMD, MSFT) in the sidebar
    2. **Select prediction timeframe** (7, 14, or 30 days)
    3. **Configure analysis parameters** (news analysis, etc.)
    4. **Click "Run Analysis"** to generate predictions
    
    The analysis will train machine learning models on the last 5 years of historical data and provide predictions for your selected timeframe.
    """)
    
    st.info(f"**Ready to analyze {display_ticker}?** Use the sidebar to configure your analysis and click 'Run Analysis' to get started.")
    
elif 'analysis_results' in st.session_state:
    results = st.session_state['analysis_results']
    last_refreshed = st.session_state.get('analysis_timestamp')
    timeframe_action = results.get('timeframe_action')
    timeframe_days = results.get('timeframe_days', len(results['predictions']) if results.get('predictions') else prediction_days)

    # Creates a header with the ticker name and when the analysis was last run
    header_col, timestamp_col = st.columns([3, 1])
    with header_col:
        st.subheader(f"{results['ticker']} Analysis Summary")
    with timestamp_col:
        if last_refreshed:
            st.caption(f"Last updated {last_refreshed.strftime('%b %d, %Y %I:%M %p')}")

    # Show the main recommendation at the top (BUY/HOLD/SELL) for the users suggestive action 
    # based on the prediction
    if timeframe_action:
        action_text = timeframe_action.get('action_text', 'N/A')
        total_return_pct = timeframe_action.get('total_return', 0) * 100
        confidence_pct = timeframe_action.get('confidence', 0) * 100
        st.success(
            f"**Recommended Action:** {action_text} · **Expected Return:** {total_return_pct:+.2f}% · "
            f"**Confidence:** {confidence_pct:.1f}%"
        )
    else:
        st.info("Model predictions are available, but no recommended action was generated.")

    # Overview - charts and predictions, Sentiment - news analysis, Rationale - how it works
    overview_tab, sentiment_tab, explain_tab = st.tabs([
        "Overview",
        "Sentiment & News",
        "Decision Rationale"
    ])

    with overview_tab:
        # This creates the main interactive chart showing historical prices
        # and future predictions on top
        
        data = results['target_df']
        if not data.empty:
            fig = go.Figure()
            last_date = data.index[-1]
            
            # Add the historical price line (the solid blue line that is already past info)
            fig.add_trace(go.Scatter(
                x=data.index,
                y=data['Close'],
                mode='lines',
                name='Historical Price',
                line=dict(color='#1f77b4', width=2.5),
                hovertemplate='<b>%{fullData.name}</b><br>' +
                             'Date: %{x}<br>' +
                             'Price: $%{y:.2f}<br>' +
                             '<extra></extra>'
            ))
            
            # Add the predicted prices (the dotted red line that is the "prediction")
            max_prediction_day = 0
            if results['predictions']:
                # Converts prediction days into actual dates
                pred_dates = [last_date + timedelta(days=pred['day']) for pred in results['predictions']]
                pred_prices = [pred['predicted_close'] for pred in results['predictions']]
                max_prediction_day = max([pred['day'] for pred in results['predictions']]) if results['predictions'] else 0
                starting_price = results['latest_price'] if 'latest_price' in results else data['Close'].iloc[-1]
                
                # Connects the last historical point to the first prediction visually
                extended_dates = [last_date] + pred_dates
                extended_prices = [starting_price] + pred_prices

                fig.add_trace(go.Scatter(
                    x=extended_dates,
                    y=extended_prices,
                    mode='lines+markers',
                    name='Price Predictions',
                    line=dict(color='rgba(255, 99, 132, 0.6)', width=2, dash='dot'),
                    marker=dict(color='rgba(255, 99, 132, 0.8)', size=6),
                    hovertemplate='<b>%{fullData.name}</b><br>' +
                                 'Date: %{x}<br>' +
                                 'Predicted Price: $%{y:.2f}<br>' +
                                 '<extra></extra>'
                ))

            # Shows last 90 days of history plus all predictions, Zoom focuses on the important part that the user 
            # immediately cares about with recent stock movement 
            zoom_start_date = last_date - timedelta(days=90)
            zoom_end_date = last_date + timedelta(days=max_prediction_day + 1)
            zoom_data = data[(data.index >= zoom_start_date) & (data.index <= zoom_end_date)]
            
            # Calculate the price range
            min_price = zoom_data['Close'].min() if not zoom_data.empty else data['Close'].min()
            max_price = zoom_data['Close'].max() if not zoom_data.empty else data['Close'].max()
            if results['predictions']:
                pred_prices = [pred['predicted_close'] for pred in results['predictions']]
                if pred_prices:
                    # Min and max range
                    min_price = min(min_price, min(pred_prices))
                    max_price = max(max_price, max(pred_prices))
            # Formatting for just a user experience of lines touching
            y_min = min_price - 1
            y_max = max_price + 1

            # Chart added items (axis, lines, titles, etc.)
            fig.update_layout(
                title=f"{results['ticker']} Stock Price and Predictions",
                xaxis_title="Date",
                yaxis_title="Price ($)",
                height=500,
                hovermode='x unified',
                legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
                xaxis=dict(
                    rangeslider=dict(visible=False),
                    type='date',
                    showgrid=True,
                    gridwidth=1,
                    gridcolor='rgba(128,128,128,0.2)',
                    range=[zoom_start_date, zoom_end_date]
                ),
                yaxis=dict(
                    showgrid=True,
                    gridwidth=1,
                    gridcolor='rgba(128,128,128,0.2)',
                    range=[y_min, y_max]
                ),
                dragmode='zoom',
                showlegend=True,
                hoverlabel=dict(
                    bgcolor="rgba(0,0,0,0.8)",
                    font_size=12,
                    font_family="Arial",
                    font_color="white"
                )
            )
            chart_config = {
                'displayModeBar': True,
                'displaylogo': False,
                'modeBarButtonsToRemove': ['pan2d', 'lasso2d', 'select2d'],
                'modeBarButtonsToAdd': ['zoom2d', 'pan2d', 'zoomIn2d', 'zoomOut2d', 'resetScale2d']
            }
            # Display the chart
            st.plotly_chart(fig, use_container_width=True, config=chart_config)

            # Shows key information below the chart
            col1, col2 = st.columns([1, 1])
            with col1:
                st.metric("Latest Price", f"${results['latest_price']:.2f}")
            if results['target_info']:
                with col2:
                    # Display the company's sector and industry
                    sector = results['target_info'].get('sector', 'N/A')
                    industry = results['target_info'].get('industry', 'N/A')
                    st.markdown(f"<div class='overview-meta'><strong>Sector:</strong> {sector}</div>", unsafe_allow_html=True)
                    st.markdown(f"<div class='overview-meta'><strong>Industry:</strong> {industry}</div>", unsafe_allow_html=True)

        # Show the key numbers from the AI predictions
        st.markdown("### AI Model Predictions")
        if results['predictions'] and timeframe_action:
            action_text = timeframe_action.get('action_text', 'N/A')
            total_return_pct = timeframe_action.get('total_return', 0) * 100
            action_confidence = timeframe_action.get('confidence', 0)
            predicted_end_price = timeframe_action.get('predicted_end_price')

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    label=f"Action ({timeframe_days} days)",
                    value=action_text,
                    delta=f"{total_return_pct:+.2f}% expected",
                    help="Recommendation based on projected price path over the selected timeframe."
                )
            with col2:
                if predicted_end_price is not None:
                    label = "Predicted Price" if timeframe_days <= 1 else f"Predicted Price (Day {timeframe_days})"
                    st.metric(label=label, value=f"${predicted_end_price:.2f}")
            with col3:
                st.metric(
                    label="Confidence", 
                    value=f"{action_confidence:.1%}",
                    help="Classifier probability associated with the recommended action."
                )
        else:
            st.info("Prediction outputs were not generated for this run.")

        # If enabled, this generates why the models made their predictions. It uses an LLM to write a summaries.
        if results.get('predictions') and results.get('timeframe_action'):
            if results.get('rationale_enabled', True):
                with st.expander("AI Rationale (LLM)", expanded=True):
                    with st.spinner("Generating rationale..."):
                        try:
                            # Calls the LLM to generate an explanation
                            rationale_text = generate_llm_rationale(results)
                            if rationale_text and not rationale_text.startswith("LLM rationale unavailable"):
                                st.markdown(format_llm_output(rationale_text))
                            else:
                                st.info("LLM rationale unavailable right now. Predictions remain complete without it.")
                        except Exception:
                            # If the LLM fails, functionality is still up, the predictions still work
                            st.info("LLM rationale unavailable right now. Predictions remain complete without it.")
            else:
                st.info("AI rationale is disabled. Enable it in the sidebar to view the narrative explanation.")

    # This tab shows all the news articles we collected and how sentiment analysis
    # interpreted them. Users can see which stories were positive, negative, or neutral.
    with sentiment_tab:
        if results['news_enabled']:
            if not results['news_df'].empty:
                all_news = results['news_df']
                st.info(f"Processing {len(all_news)} news stories with LLM sentiment analysis")

                # Create a chart showing how sentiment changed over time
                if results['sentiment_data']:
                    filtered_sentiment = {date_str: val for date_str, val in results['sentiment_data'].items()}
                    if filtered_sentiment:
                        # Convert the sentiment dictionary into a DataFrame for plotting purposes
                        sentiment_df = pd.DataFrame(list(filtered_sentiment.items()), columns=['Date', 'Sentiment'])
                        sentiment_df['Date'] = pd.to_datetime(sentiment_df['Date'])
                        sentiment_df = sentiment_df.sort_values('Date')
                        
                        # Create a line chart showing sentiment scores over time. 
                        # Positive values - good news, negative - bad news, 0 - neutral
                        fig_sentiment = px.line(
                            sentiment_df,
                            x='Date',
                            y='Sentiment',
                            title=f"{results['ticker']} News Sentiment Over Time"
                        )
                        # Horizontal line for neutral point of sentiment
                        fig_sentiment.add_hline(y=0, line_dash="dash", line_color="gray")
                        min_date = sentiment_df['Date'].min()
                        max_date = sentiment_df['Date'].max()
                        padding = pd.Timedelta(days=2)

                        fig_sentiment.update_layout(
                            xaxis=dict(
                                range=[min_date - padding, max_date + padding],
                                showgrid=True,
                                gridwidth=1,
                                gridcolor='rgba(128,128,128,0.2)'
                            ),
                            yaxis=dict(
                                range=[-1.0, 1.0],
                                showgrid=True,
                                gridwidth=1,
                                gridcolor='rgba(128,128,128,0.2)',
                                tickmode='linear',
                                tick0=-1.0,
                                dtick=0.2
                            ),
                            hovermode='x unified',
                            hoverlabel=dict(
                                bgcolor="rgba(0,0,0,0.8)",
                                font_size=12,
                                font_family="Arial",
                                font_color="white"
                            )
                        )
                        sentiment_config = {
                            'displayModeBar': True,
                            'displaylogo': False,
                            'modeBarButtonsToRemove': ['pan2d', 'lasso2d', 'select2d'],
                            'modeBarButtonsToAdd': ['zoom2d', 'pan2d', 'zoomIn2d', 'zoomOut2d', 'resetScale2d']
                        }
                        st.plotly_chart(fig_sentiment, use_container_width=True, config=sentiment_config)
                    else:
                        st.info("No significant sentiment data found for visualization.")

                # Display each news article with its sentiment score so users can see what news influenced the predictions
                st.markdown("### News Stories")
                
                # Create a mapping to match news articles with their sentiment scores
                story_index_mapping = {}
                if results.get('individual_stories'):
                    for story_key, story_info in results['individual_stories'].items():
                        original_idx = story_info.get('original_index')
                        if original_idx is not None:
                            story_index_mapping[original_idx] = story_key

                # Loop through each news article and display it with sentiment info
                for idx, row in all_news.iterrows():
                    sentiment_score = "N/A"
                    sentiment_label = "N/A"
                    
                    # Try to get the sentiment score for this specific story
                    if results.get('story_scores') and story_index_mapping:
                        if idx in story_index_mapping:
                            story_key = story_index_mapping[idx]
                            if story_key in results['story_scores']:
                                score = results['story_scores'][story_key]
                                sentiment_score = f"{score:.3f}"
                                # Classify as positive, negative, or neutral based on the score
                                sentiment_label = "Positive" if score > 0.1 else "Negative" if score < -0.1 else "Neutral"
                            else:
                                # If we don't have a story specific score, just use daily average
                                date_str = row['datetime'].strftime('%Y-%m-%d') if pd.notna(row['datetime']) else None
                                if date_str and date_str in results['sentiment_data']:
                                    score = results['sentiment_data'][date_str]
                                    sentiment_score = f"{score:.3f} (daily avg)"
                                    sentiment_label = "Positive" if score > 0.1 else "Negative" if score < -0.1 else "Neutral"

                    published_date = "Date not available"
                    if pd.notna(row['datetime']):
                        published_date = row['datetime'].strftime('%b %d, %Y')
                    if row.get('url') and row['url'].strip():
                        st.markdown(f"**[{row['title']}]({row['url']})**")
                    else:
                        st.write(f"**{row['title']}**")

                    st.write(f"**Published:** {published_date} | Sentiment: {sentiment_label} ({sentiment_score})")
                    if row['description']:
                        st.write(f"*{row['description'][:200]}...*")
                    st.write("---")
            else:
                st.info("No recent news found for this ticker.")
        else:
            st.info("News and sentiment analysis is disabled. Enable it in the sidebar to see the news breakdown.")

    # This tab explains how the models work and why they made their predictions.
    with explain_tab:
        st.markdown("### Why the models chose this action")
        if timeframe_action:
            # Explain the two main models which is the regressor and classifier
            st.write(
                "- **Price outlook (Regressor):** Predicts the dotted line on the chart by estimating future closing prices."
            )
            st.write(
                "- **Action confidence (Classifier):** Chooses Buy/Hold/Sell by evaluating those projected returns."
            )
            st.write(
                "- **Sentiment adjustments:** News tone and momentum influence the forecast when enabled."
            )
            st.markdown("#### Quick facts")
            facts_col1, facts_col2 = st.columns(2)
            with facts_col1:
                st.metric(
                    "Projected return",
                    f"{timeframe_action.get('total_return', 0) * 100:+.2f}%",
                    help="Net change between today and the end of the selected timeframe."
                )
                if timeframe_action.get('predicted_end_price') is not None:
                    st.metric(
                        "Predicted end price",
                        f"${timeframe_action['predicted_end_price']:.2f}",
                        help="Closing price the regressor forecasts for the final day."
                    )
            with facts_col2:
                st.metric(
                    "Model confidence",
                    f"{timeframe_action.get('confidence', 0):.1%}",
                    help="Probability the classifier assigns to this action."
                )
                st.metric(
                    "Time horizon",
                    f"{timeframe_days} days",
                    help="Number of days included in this forecast window."
                )
        else:
            st.info("Run an analysis to see how the models justified the recommendation.")

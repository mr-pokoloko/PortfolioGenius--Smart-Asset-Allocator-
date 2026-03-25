import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import plotly.graph_objs as go
import plotly.express as px
import time

# ---------------------------
# Company to ticker mapping
# ---------------------------
COMPANY_TICKERS = {
    "Apple": ("AAPL", "US"),
    "Microsoft": ("MSFT", "US"),
    "Alphabet (Google) - Class A": ("GOOGL", "US"),
    "Alphabet (Google) - Class C": ("GOOG", "US"),
    "Amazon": ("AMZN", "US"),
    "Tesla": ("TSLA", "US"),
    "Meta Platforms (Facebook)": ("META", "US"),
    "NVIDIA": ("NVDA", "US"),
    "Netflix": ("NFLX", "US"),
    "Intel": ("INTC", "US"),
    "Oracle": ("ORCL", "US"),
    "IBM": ("IBM", "US"),
    "Cisco Systems": ("CSCO", "US"),
    "Adobe": ("ADBE", "US"),
    "Qualcomm": ("QCOM", "US"),
    "PayPal": ("PYPL", "US"),
    "Shopify": ("SHOP", "US"),
    "Visa": ("V", "US"),
    "Mastercard": ("MA", "US"),
    "JPMorgan Chase": ("JPM", "US"),
    "Goldman Sachs": ("GS", "US"),
    "Morgan Stanley": ("MS", "US"),
    "Walmart": ("WMT", "US"),
    "Procter & Gamble": ("PG", "US"),
    "Coca-Cola": ("KO", "US"),
    "PepsiCo": ("PEP", "US"),
    "McDonald's": ("MCD", "US"),
    "Starbucks": ("SBUX", "US"),
    # Europe
    "SAP SE": ("SAP", "EU"),
    "BHP Group": ("BHP", "EU"),
    "Rio Tinto": ("RIO", "EU"),
    "BP (London)": ("BP.L", "EU"),
    "HSBC Holdings (London)": ("HSBA.L", "EU"),
    "Shell PLC (Class A)": ("SHEL.L", "EU"),
    "Unilever PLC": ("ULVR.L", "EU"),
    "LVMH": ("MC.PA", "EU"),
    "Siemens": ("SIE.DE", "EU"),
    "Volkswagen": ("VOW3.DE", "EU"),
    "BMW": ("BMW.DE", "EU"),
    "Airbus": ("AIR.PA", "EU"),
    "ABB": ("ABBN.SW", "EU"),
    "GlaxoSmithKline": ("GSK.L", "EU"),
    "Novartis": ("NOVN.SW", "EU"),
    "Roche": ("ROG.SW", "EU"),
    "AstraZeneca": ("AZN", "EU"),
    "TotalEnergies": ("TTE", "EU"),
    # Asia / APAC
    "Samsung Electronics": ("005930.KS", "Asia"),
    "Taiwan Semiconductor (TSMC)": ("TSM", "Asia"),
    "Toyota Motor": ("TM", "Asia"),
    "Sony Group": ("SONY", "Asia"),
    "Alibaba Group": ("BABA", "Asia"),
    "Alibaba (Hong Kong)": ("9988.HK", "Asia"),
    "Tencent": ("0700.HK", "Asia"),
    "Paytm (NSE example)": ("PAYTM.NS", "Asia"),
    "Reliance Industries": ("RELIANCE.NS", "Asia"),
    "Infosys": ("INFY.NS", "Asia"),
    "Tata Consultancy Services": ("TCS.NS", "Asia"),
    "HDFC Bank (NSE/ADR)": ("HDB", "Asia"),
    "Tencent Music (HK)": ("TME", "Asia"),
    "Baidu": ("BIDU", "US")
}

# ---------------------------
# Helper functions
# ---------------------------
def fetch_data(tickers, period='2y', interval='1d'):
    """Fetch historical OHLCV for a list of tickers using yfinance."""
    data = {}
    progress_bar = st.progress(0)
    total = len(tickers)
    
    for i, t in enumerate(tickers):
        tk = yf.Ticker(t)
        try:
            df = tk.history(period=period, interval=interval, auto_adjust=False, actions=False)
        except Exception as e:
            st.warning(f"Error fetching {t}: {e}")
            df = pd.DataFrame()
        
        if df is None or df.empty:
            pass 
        else:
            if 'Close' not in df.columns or 'Volume' not in df.columns:
                pass
            else:
                df = df[['Close', 'Volume']].copy()
                df.dropna(inplace=True)
                df.index = pd.to_datetime(df.index)
                data[t] = df
        
        progress_bar.progress((i + 1) / total)
        
    progress_bar.empty()
    return data

def get_exchange_rates(base_currency):
    """Fetch current exchange rates relative to the selected base currency."""
    # Common pairs to track
    targets = ['USD', 'EUR', 'INR', 'GBP', 'JPY', 'CNY']
    rates = {}
    
    # If base is USD, we fetch TARGET=X. If base is INR, we fetch INR=X (inverse) or USDINR=X
    # yfinance standard is typically USD{TARGET}=X for major pairs
    
    tickers_to_fetch = []
    for t in targets:
        if t != base_currency:
            # Construct standard pair formatted for Yahoo Finance
            # Try Base+Target=X first
            tickers_to_fetch.append(f"{base_currency}{t}=X")
    
    if not tickers_to_fetch:
        return {}

    try:
        data = yf.download(tickers_to_fetch, period="1d", progress=False)['Close']
        if not data.empty:
            current = data.iloc[-1]
            for ticker_symbol in tickers_to_fetch:
                target_code = ticker_symbol.replace(base_currency, "").replace("=X", "")
                try:
                    val = current[ticker_symbol]
                    # Handle if val is a Series or float
                    if isinstance(val, pd.Series):
                        val = val.iloc[0]
                    rates[target_code] = val
                except:
                    pass
    except Exception as e:
        st.sidebar.error(f"Could not fetch FX rates: {e}")
        
    return rates

def make_features(df, n_lags=5):
    """Create lag features for return prediction."""
    df = df.copy()
    df['return'] = df['Close'].pct_change()
    for lag in range(1, n_lags+1):
        df[f'ret_lag_{lag}'] = df['return'].shift(lag)
    df['vol_rolling'] = df['return'].rolling(window=10, min_periods=1).std().fillna(0)
    df.dropna(inplace=True)
    if df.empty:
        return pd.DataFrame(), pd.Series(dtype=float), df
    X = df[[c for c in df.columns if c.startswith('ret_lag_')] + ['vol_rolling', 'Volume']]
    y = df['return']
    return X, y, df

def train_model(X, y):
    if X.empty or len(X) < 10:
        return None, None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    return model, mse

def predict_horizon(model, recent_X, horizon=5):
    """Iteratively predict percentage returns for next `horizon` periods."""
    if model is None or recent_X is None or recent_X.empty:
        return [0.0] * horizon
    preds = []
    last = recent_X.copy()
    for _ in range(horizon):
        try:
            p = model.predict(last.values.reshape(1, -1))[0]
        except Exception:
            p = 0.0
        preds.append(p)
        # shift lag features
        lag_keys = [c for c in last.index if c.startswith('ret_lag_')]
        if lag_keys:
            new_lags = [p] + [last[k] for k in lag_keys[:-1]]
            last.loc[lag_keys] = new_lags
        # naive update to vol_rolling
        last['vol_rolling'] = max(0.0, last['vol_rolling'] * 0.98 + abs(p) * 0.02)
    return preds

def compute_portfolio_metrics(weights, expected_returns, cov_matrix):
    port_return = np.dot(weights, expected_returns)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return port_return, port_vol

# ---------------------------
# Genetic Algorithm for Allocation
# ---------------------------
def random_weights(n):
    w = np.random.rand(n)
    return w / w.sum()

def crossover(a, b):
    cut = np.random.randint(1, len(a))
    child = np.concatenate([a[:cut], b[cut:]])
    child = np.abs(child)
    return child / child.sum()

def mutate(w, rate=0.1):
    i = np.random.randint(len(w))
    change = np.random.normal(0, rate)
    w[i] = max(0, w[i] + change)
    return w / w.sum()

def ga_optimize(expected_returns, cov_matrix, pop_size=200, generations=200, risk_aversion=1.0):
    n = len(expected_returns)
    if n == 0:
        return np.array([]), 0.0

    pop = [random_weights(n) for _ in range(pop_size)]
    best = None
    best_score = -np.inf
    
    for gen in range(generations):
        scores = []
        for ind in pop:
            r, v = compute_portfolio_metrics(ind, expected_returns, cov_matrix)
            score = r - risk_aversion * v
            scores.append((score, ind))
            if score > best_score:
                best_score = score
                best = ind.copy()
        
        scores.sort(key=lambda x: x[0], reverse=True)
        selected = [ind for (_, ind) in scores[: max(2, int(0.3*pop_size))]]
        new_pop = selected.copy()
        while len(new_pop) < pop_size:
            parents = np.random.choice(len(selected), 2)
            child = crossover(selected[parents[0]], selected[parents[1]])
            if np.random.rand() < 0.2:
                child = mutate(child, rate=0.05)
            new_pop.append(child)
        pop = new_pop
    return best, best_score

# ---------------------------
# Sentiment
# ---------------------------
analyzer = SentimentIntensityAnalyzer()

def news_sentiment(ticker, n_headlines=10):
    try:
        tk = yf.Ticker(ticker)
        news = tk.news
        if not news:
            return 0.0, []
        headlines = [item.get('title', '') for item in news[:n_headlines]]
        scores = [analyzer.polarity_scores(h)['compound'] for h in headlines if h]
        return (np.mean(scores) if scores else 0.0), headlines
    except Exception:
        return 0.0, []


# ---------------------------
# UI: Streamlit
# ---------------------------
st.set_page_config(page_title='PortfolioGenius v2 (Money & FX)', layout='wide')
st.title('Stock')

all_defined_tickers = [val[0] for val in COMPANY_TICKERS.values()]
all_tickers_string = ",".join(all_defined_tickers)

if 'tickers_input' not in st.session_state:
    st.session_state['tickers_input'] = all_tickers_string
if 'last_refresh' not in st.session_state:
    st.session_state['last_refresh'] = 0
if 'submitted' not in st.session_state:
    st.session_state['submitted'] = False

if st.button('Run All Analysis'):
    st.session_state['submitted'] = True
    st.rerun()

# Sidebar inputs
st.sidebar.header('Configuration')

# Currency Selection
base_currency = st.sidebar.selectbox('Base Currency', ['USD', 'INR', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD'], index=0)

# Display Exchange Rates
st.sidebar.markdown("---")
st.sidebar.subheader(f"💱 Live Rates (1 {base_currency})")
fx_rates = get_exchange_rates(base_currency)
if fx_rates:
    for curr, rate in fx_rates.items():
        st.sidebar.write(f"**{curr}**: {rate:.4f}")
else:
    st.sidebar.caption("Rates unavailable or Base=Target")
st.sidebar.markdown("---")

region_choice = st.sidebar.radio('Region filter', options=['All', 'US', 'EU', 'Asia'], index=0)

if region_choice == 'All':
    company_options = list(COMPANY_TICKERS.keys())
else:
    company_options = [name for name, (_, reg) in COMPANY_TICKERS.items() if reg == region_choice]

if not company_options:
    company_options = ['No companies available for this region']

company_multi = st.sidebar.multiselect('Select Companies', options=company_options)

selected_tickers = []
for comp in company_multi:
    if comp in COMPANY_TICKERS:
        selected_tickers.append(COMPANY_TICKERS[comp][0])

if selected_tickers:
    st.sidebar.caption("Selected: **" + ", ".join(selected_tickers) + "**")

if st.sidebar.button('Copy Selected to Input'):
    if selected_tickers:
        st.session_state['tickers_input'] = ", ".join(selected_tickers)
        st.rerun()

with st.sidebar.form('config_form'):
    tickers_input = st.text_input('Tickers (comma separated)', key='tickers_input')
    
    budget = st.number_input(f'Budget ({base_currency})', min_value=100.0, value=10000.0, step=100.0)
    risk_level = st.slider('Risk level (0 conservative — 1 aggressive)', min_value=0.0, max_value=1.0, value=0.5)
    horizon = st.slider('Prediction horizon (periods)', min_value=1, max_value=30, value=7)
    
    live_mode = st.checkbox('Live / Intraday mode', value=False)
    if live_mode:
        interval = st.selectbox('Intraday interval', options=['1m', '2m', '5m', '15m', '30m', '60m'], index=2)
        period = st.selectbox('Intraday period', options=['1d', '2d', '5d', '7d'], index=0)
    else:
        interval = st.selectbox('Daily interval', options=['1d'], index=0)
        period = st.selectbox('Historical lookback', options=['6mo', '1y', '2y', '5y'], index=2)
        
    auto_refresh = st.checkbox('Enable Auto-refresh', value=False)
    refresh_secs = st.number_input('Refresh every N seconds', min_value=5, value=30, step=5)
    
    form_submit = st.form_submit_button('Submit')

should_run = form_submit or st.session_state['submitted']

if auto_refresh:
    now = time.time()
    elapsed = now - st.session_state['last_refresh']
    if elapsed < refresh_secs:
        st.sidebar.write(f'Next refresh in {int(refresh_secs - elapsed)}s')
    else:
        st.session_state['last_refresh'] = now
        st.rerun()

if st.sidebar.button('Force Refresh'):
    st.session_state['last_refresh'] = time.time()
    st.rerun()

# Main Logic
if should_run:
    if st.session_state['submitted']:
        st.session_state['submitted'] = False

    tickers = [t.strip().upper() for t in st.session_state['tickers_input'].split(',') if t.strip()]
    
    if len(tickers) < 1:
        st.error('Please enter at least 1 ticker.')
    else:
        st.info(f'Fetching data for {len(tickers)} ticker(s) — interval={interval}, period={period}...')
        data = fetch_data(tickers, period=period, interval=interval)

        if not data:
            st.error('No data fetched. Try different interval/period or check ticker symbols.')
        else:
            models = {}
            preds_horizon = {}
            mean_returns = []
            last_closes = []
            vol_list = []
            df_list = []
            valid_tickers = []

            st.write("Training models and predicting...")
            train_progress = st.progress(0)
            
            data_keys = list(data.keys())
            
            for i, t in enumerate(data_keys):
                X, y, df = make_features(data[t], n_lags=5)
                model, mse = train_model(X, y)
                
                if model is None:
                    train_progress.progress((i + 1) / len(data_keys))
                    continue

                models[t] = model
                
                last_X = X.iloc[-1] if not X.empty else pd.Series()
                preds = predict_horizon(model, last_X, horizon=horizon)
                preds_horizon[t] = preds
                
                mean_returns.append(np.mean(preds) if preds else 0.0)
                vol_list.append(np.std(preds) if preds else 0.0)
                last_closes.append(data[t]['Close'].iloc[-1])
                
                s = data[t]['Close'].pct_change().dropna()
                df_list.append(s)
                valid_tickers.append(t)
                
                train_progress.progress((i + 1) / len(data_keys))
            
            train_progress.empty()

            if not valid_tickers:
                st.error("Insufficient data to generate predictions for any valid ticker.")
            else:
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.subheader(f'Close Prices (Source Currency)')
                    fig = go.Figure()
                    for t in valid_tickers:
                        df = data[t]
                        plot_df = df if len(df) <= 1000 else df.iloc[-1000:]
                        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['Close'], name=t, mode='lines'))
                    fig.update_layout(xaxis_rangeslider_visible=True)
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    st.subheader('News Sentiment')
                    srows = []
                    with st.spinner('Fetching news...'):
                        for t in valid_tickers:
                            sent, headlines = news_sentiment(t)
                            srows.append({
                                'Ticker': t,
                                'Score': round(sent, 3),
                                'Top Headline': headlines[0] if headlines else "N/A"
                            })
                    sdf = pd.DataFrame(srows)
                    st.dataframe(sdf)

                expected_returns = np.array(mean_returns)
                if len(df_list) > 1:
                    min_len = min(len(s) for s in df_list)
                    if min_len <= 1:
                        cov_matrix = np.diag(np.array(vol_list) ** 2)
                    else:
                        stacked = np.vstack([s[-min_len:] for s in df_list])
                        cov_matrix = np.cov(stacked)
                else:
                    cov_matrix = np.array([[vol_list[0] ** 2]]) if vol_list else np.array([[0.0]])

                st.subheader(f'Projected Return over next {horizon} periods (%)')
                pr_df = pd.DataFrame({t: np.round(np.array(preds_horizon[t]) * 100, 5) for t in preds_horizon})
                st.dataframe(pr_df.T)

                # Genetic Algorithm optimize
                st.subheader('Optimized Allocation & Money Value')
                risk_aversion = 1.5 - risk_level * 1.2
                
                if len(expected_returns) == 1:
                    best_alloc = np.array([1.0])
                else:
                    with st.spinner('Optimizing portfolio...'):
                        best_alloc, score = ga_optimize(expected_returns, cov_matrix, pop_size=150, generations=150, risk_aversion=risk_aversion)
                
                if best_alloc is not None:
                    best_alloc = np.round(best_alloc, 6)
                    
                    # --- NEW: Money Calculations ---
                    # Create basic dataframe
                    alloc_df = pd.DataFrame({
                        'Ticker': valid_tickers,
                        'Allocation %': best_alloc,
                        'Exp. Return (%)': expected_returns, 
                    })
                    
                    # Filter out zero allocations for cleaner view
                    alloc_df = alloc_df[alloc_df['Allocation %'] > 0.001].copy()
                    
                    # Calculate Money Values
                    # 1. Invested Amount
                    alloc_df[f'Invested ({base_currency})'] = alloc_df['Allocation %'] * budget
                    
                    # 2. Projected Profit Amount (Invested * Return Rate)
                    # Note: expected_returns is a decimal (e.g., 0.05 for 5%)
                    alloc_df[f'Est. Profit ({base_currency})'] = alloc_df[f'Invested ({base_currency})'] * alloc_df['Exp. Return (%)']
                    
                    # 3. Total Value (Invested + Profit)
                    alloc_df[f'Projected Value ({base_currency})'] = alloc_df[f'Invested ({base_currency})'] + alloc_df[f'Est. Profit ({base_currency})']
                    
                    # 4. Profit Margin %
                    alloc_df['Profit Margin (%)'] = alloc_df['Exp. Return (%)'] * 100
                    
                    # Formatting for display
                    alloc_df['Allocation %'] = (alloc_df['Allocation %'] * 100).map('{:.2f}%'.format)
                    alloc_df['Exp. Return (%)'] = (alloc_df['Exp. Return (%)'] * 100).map('{:.2f}%'.format)
                    alloc_df['Profit Margin (%)'] = alloc_df['Profit Margin (%)'].map('{:.2f}%'.format)
                    
                    alloc_df = alloc_df.sort_values(by=f'Invested ({base_currency})', ascending=False)
                    
                    st.table(alloc_df)

                    port_r, port_v = compute_portfolio_metrics(best_alloc, expected_returns, cov_matrix)
                    
                    # Total Portfolio Financials
                    total_invested = budget
                    total_profit = budget * port_r
                    total_value = budget + total_profit
                    
                    st.markdown("### Portfolio Financial Summary")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total Investment", f"{base_currency} {total_invested:,.2f}")
                    c2.metric("Est. Total Profit", f"{base_currency} {total_profit:,.2f}", delta=f"{port_r*100:.2f}% ROI")
                    c3.metric("Projected Total Value", f"{base_currency} {total_value:,.2f}")
                    c4.metric("Risk (Volatility)", f"{port_v * 100:.2f}%")

                    # Backtest
                    st.subheader('Historical Backtest (Naive)')
                    if len(df_list) > 0 and len(best_alloc) == len(df_list):
                        min_len = min([len(s) for s in df_list])
                        if min_len > 10:
                            stacked = np.vstack([s[-min_len:] for s in df_list])
                            port_hist = np.dot(best_alloc, stacked)
                            cum = np.cumprod(1 + port_hist) - 1
                            ref_index = data[valid_tickers[0]].index[-min_len:]
                            bt_df = pd.DataFrame({'Date': ref_index, 'Cumulative Return': cum})
                            fig2 = px.line(bt_df, x='Date', y='Cumulative Return', title='Portfolio Performance')
                            st.plotly_chart(fig2, use_container_width=True)
                        else:
                            st.warning('Not enough historical data points to backtest.')
                    else:
                        st.warning('Backtest unavailable.')
                else:
                    st.error("Optimization failed.")

                st.success('Analysis Complete!')
else:
    st.info('Select tickers in the sidebar and click "Submit" to start.')
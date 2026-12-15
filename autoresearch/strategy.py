import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from sklearn.preprocessing import RobustScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, GaussianNoise, TimeDistributed, Layer
from tensorflow.keras.callbacks import Callback, EarlyStopping
from tensorflow.keras.losses import Huber
import tensorflow as tf
import random
import os
import sys
import datetime
import json
import hashlib

class Logger(object):
    def __init__(self, filename="results/strategy.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)  
        self.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

os.makedirs("results/logs", exist_ok=True)
timestamp_log = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
if not isinstance(sys.stdout, Logger):
    sys.stdout = Logger(f"results/logs/strategy_{timestamp_log}.log")

from autoresearch import data as data_mod

# ==========================================
#      GLOBAL SEED FOR REPRODUCIBILITY
# ==========================================
def set_seeds(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

#set_seeds()

# ==========================================
# PHASE 1: UNIVERSE SELECTION & BETA MAPPING
# ==========================================

def get_high_beta_targets(etf_ticker:str, stock_tickers:list[str], api:str, start_date:str, end_date:str, min_beta:float=0.3) -> dict:
    """
    Calculates the Beta of potential target stocks against the ETF using 1-minute Tiingo data.
    Uses Dimson Adjustment to account for non-synchronous trading/lead-lag effects.
    
    Research Ref: High beta portfolios yield higher returns when direction is predicted correctly.
    """
    print(f"--- Mapping Beta for {etf_ticker} Universe with Dimson Adjustment ---")

    data = data_mod.get_beta_data(etf_ticker, stock_tickers, start_date, end_date, api)
    
    if data.empty or len(data.columns) < 2:
        print("Not enough data to calculate beta. Need at least ETF and one stock.")
        return {}
        
    high_beta_stocks = {}
    
    # Iterate through stocks that were successfully downloaded
    available_stocks = [s for s in stock_tickers if s in data.columns and s != etf_ticker]
    
    for stock in available_stocks:
        beta, _ = data_mod.calculate_dimson_beta(data, stock, etf_ticker)
        
        if beta > min_beta:
            print(f"Selected {stock} | Adjusted Beta: {beta:.2f} (Amplification Factor)")
            high_beta_stocks[stock] = beta
    
    pd.DataFrame(high_beta_stocks, index=["beta"]).T.sort_values(by="beta", ascending=False).to_csv("./results/high_beta_stocks.csv")

    return high_beta_stocks

# ==========================================
# PHASE 2: DATA ENGINEERING & DENOISING
# ==========================================

def frac_diff_fast(series, d, thres=1e-4):
    w = [1.]
    for k in range(1, len(series)):
        w_ = -w[-1] * (d - k + 1) / k
        if abs(w_) < thres:
            break
        w.append(w_)
    w = np.array(w)[::-1]
    
    width = len(w) - 1
    if width >= len(series):
        return pd.Series(np.nan, index=series.index)
        
    series_f = series.ffill().dropna().values
    res_conv = np.convolve(series_f, w, mode='valid')
    
    res = pd.Series(np.nan, index=series.index)
    res.iloc[width:] = res_conv
    return res

def get_series_hash(series):
    # Hash the pandas object (index and values)
    hash_array = pd.util.hash_pandas_object(series, index=True)
    return hashlib.md5(hash_array.values).hexdigest()

def apply_frac_diff(df, p_val_threshold=0.05, cache_file="data/frac_diff_cache.json"):
    print("\n--- Applying Fractional Differentiation ---")
    df_out = df.copy()
    
    cache = {}
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r") as f:
                cache = json.load(f)
        except json.JSONDecodeError:
            pass
            
    cache_updated = False
    series_dir = "data/frac_diff_series"
    os.makedirs(series_dir, exist_ok=True)
    
    for col in df_out.columns:
        # Legacy cache migration handling
        if col in cache and isinstance(cache[col], str):
            cache[col] = {"status": cache[col]}
            cache_updated = True

        series = df_out[col].replace([np.inf, -np.inf], np.nan).dropna()
        if len(series) < 100:
            continue
            
        current_hash = get_series_hash(series)
        is_stationary = None
        
        if col in cache:
            cached_info = cache[col]
            if cached_info.get("status") == "stationary":
                print(f"[{col}] Cached: Stationary -> d=0.0")
                continue
            elif cached_info.get("status") == "non_stationary":
                if cached_info.get("hash") == current_hash:
                    # Hash matches, try to load from CSV
                    csv_path = os.path.join(series_dir, f"{col}.csv")
                    if os.path.exists(csv_path):
                        try:
                            # Load the diffed series
                            loaded_series = pd.read_csv(csv_path, index_col=0, parse_dates=True).squeeze("columns")
                            df_out[col] = loaded_series
                            print(f"[{col}] Loaded cached FracDiff series (hash matched, d={cached_info.get('d_optimal', 'unknown')})")
                            continue # Successfully loaded, skip calculation
                        except Exception as e:
                            print(f"[{col}] Error loading cached CSV: {e}. Recalculating...")
                    else:
                        print(f"[{col}] CSV cache missing for matched hash. Recalculating...")
                else:
                    print(f"[{col}] Hash mismatch (data changed). Recalculating...")
                
                is_stationary = False # Set to false to trigger recalculation below
                
        # If we reach here, we need to calculate (either no cache, hash mismatch, missing CSV, or not checked yet)
        if is_stationary is None:
            try:
                pval = adfuller(series)[1]
            except:
                continue
                
            if pval <= p_val_threshold:
                print(f"[{col}] ADF P-Val: {pval:.4f} (Stationary) -> d=0.0")
                cache[col] = {"status": "stationary"} # Option B: no hash needed for stationary
                cache_updated = True
                continue
            else:
                is_stationary = False
                print(f"[{col}] ADF P-Val: {pval:.4f} (Non-Stationary)")
                
        if is_stationary is False:
            # If not stationary, search for optimal d for the specific data
            d_optimal = 1.0
            for d in np.arange(0.1, 1.0, 0.1):
                diffed = frac_diff_fast(df_out[col], d).replace([np.inf, -np.inf], np.nan).dropna()
                if len(diffed) > 100:
                    try:
                        if adfuller(diffed)[1] <= p_val_threshold:
                            d_optimal = d
                            break
                    except:
                        pass
                        
            print(f"[{col}] Applied FracDiff with specific d={d_optimal:.1f}")
            diffed_series = frac_diff_fast(df_out[col], d_optimal)
            df_out[col] = diffed_series
            
            # Save to CSV
            csv_path = os.path.join(series_dir, f"{col}.csv")
            diffed_series.to_csv(csv_path, header=True)
            
            # Update cache
            cache[col] = {
                "status": "non_stationary",
                "hash": current_hash,
                "d_optimal": d_optimal
            }
            cache_updated = True
        
    if cache_updated:
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, "w") as f:
            json.dump(cache, f, indent=4)
            
    return df_out

def prepare_etf_data(ticker, api:str, start_date:str, end_date:str, market_ticker="QQQ", dwt_window=128, min_return_bps=0.0003, target_horizon_minutes=5):
    """
    Fetches and preprocesses ETF data for the Source Domain using Tiingo.
    """
    print(f"\n--- Ingesting & Denoising Source Data ({ticker}) ---")
    
    raw_data = data_mod.get_data(ticker, start_date, end_date, api)
    market_data = data_mod.get_data(market_ticker, start_date, end_date, api)
    
    if raw_data is None or raw_data.empty:
        print(f"No data downloaded for {ticker}. Exiting.")
        return pd.DataFrame(), pd.Series()
        
    if market_data is None or market_data.empty:
        print(f"Warning: No market data downloaded for {market_ticker}. Proceeding without it.")
        market_data = pd.DataFrame(index=raw_data.index)
        
    # Align market data to raw_data index using forward fill
    market_close = market_data['close'].reindex(raw_data.index).ffill()
    
    # Create a new DataFrame for our features
    df = pd.DataFrame(raw_data, index=raw_data.index)

    # Drop the initial NaNs created by the rolling DWT window
    df.dropna(subset=['close'], inplace=True)
    
    # 4. Feature Engineering: Technicals on the Denoised Data
    epsilon = 1e-8
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + epsilon)
    df['rsi'] = 100 - (100 / (1 + rs))

    hl_range = df['high'] - df['low'] + epsilon

    # 1. Garman-Klass Volatility
    log_hl = np.log(df['high'] / df['low'])
    log_co = np.log((df['close'] + epsilon) / (df['open'] + epsilon))
    df['garman_klass'] = 0.5 * (log_hl**2) - (2 * np.log(2) - 1) * (log_co**2)

    # 2. Bar Morphology
    df['body_size'] = abs(df['close'] - df['open']) / hl_range
    df['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / hl_range
    df['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / hl_range

    # 3. Close Location Value (CLV)
    df['clv'] = ((df['close'] - df['low']) - (df['high'] - df['close'])) / hl_range

    # 4. Rolling Z-Score of Returns (60-minute window)
    df['returns'] = df['close'].pct_change()
    
    df['date'] = df.index.date
    df['is_first_bar'] = df['date'] != df['date'].shift(1)
    # Overwrite return for the first bar (Close to Open)
    df.loc[df['is_first_bar'], 'returns'] = (df['close'] - df['open']) / (df['open'] + epsilon)

    rolling_mean = df['returns'].rolling(window=60).mean()
    rolling_std = df['returns'].rolling(window=60).std()
    df['return_zscore'] = (df['returns'] - rolling_mean) / (rolling_std + epsilon)
    df['return_zscore'] = df['return_zscore'].clip(-10, 10)
    
    # Time-of-day features
    # Assuming index is timezone aware or at least consistent.
    minutes_from_open = (df.index.hour - 9) * 60 + df.index.minute - 30
    df['sin_time'] = np.sin(2 * np.pi * minutes_from_open / 390.0)
    df['cos_time'] = np.cos(2 * np.pi * minutes_from_open / 390.0)
    df['is_first_hour'] = (minutes_from_open < 60).astype(float)
    
    # 5. Multi-Timeframe Context (Macro Trend)
    df['ma_60'] = df['close'].rolling(window=60).mean()
    df['dist_from_1h_ma'] = (df['close'] - df['ma_60']) / (df['ma_60'] + epsilon)
    
    # 1 day MA distance (approx 390 trading minutes in a day)
    df['ma_390'] = df['close'].rolling(window=390).mean()
    df['dist_from_1d_ma'] = (df['close'] - df['ma_390']) / (df['ma_390'] + epsilon)
    
    # --- ADD NON-STATIONARY FEATURES FOR FRACDIFF ---
    df['log_close'] = np.log(df['close'] + epsilon)
    df['log_ma_60'] = np.log(df['ma_60'] + epsilon)
    df['log_ma_390'] = np.log(df['ma_390'] + epsilon)
    
    df.drop(columns=['ma_60', 'ma_390'], inplace=True)
    
    # 6. Cross-Asset Features (Market Correlation)
    if not market_close.empty:
        df['market_return_1m'] = market_close.pct_change()
        df['market_return_60m'] = (market_close / market_close.shift(60)) - 1
    
    # 7. Create Target BEFORE scaling
    # Multi-step cumulative return prediction
    # If target_horizon_minutes = 5, we look at the return 5 minutes from now compared to now
    df['future_return'] = np.log(df['close'].shift(-target_horizon_minutes) / df['close']) * 100
    
    # Nullify targets that cross the overnight boundary
    df['target_date'] = df['date'].shift(-target_horizon_minutes)
    df['crosses_overnight'] = df['date'] != df['target_date']
    df.loc[df['crosses_overnight'], 'future_return'] = 0.0
    
    df['target'] = df['future_return']

    # Clean up the initial NaNs from MA windows and shifts, preserving chronological sequence
    # 390 is our largest lookback window now (1 day MA)
    df = df.iloc[390:].copy()
    df.ffill(inplace=True)
    df.dropna(inplace=True) # Drop remaining edge cases, including the shift(-target_horizon) NaN rows

    features_df = df.drop(list(raw_data.columns) + ['future_return', 'date', 'is_first_bar', 'target_date', 'crosses_overnight'], axis=1, errors='ignore')
    
    # Apply Fractional Differentiation
    features_df = apply_frac_diff(features_df)
    
    # Drop rows with NaNs introduced by the frac_diff weights window
    features_df.dropna(inplace=True)
    
    return features_df

def prepare_exact_portfolio_returns(beta_map, api:str, start_date:str, end_date:str, etf_closes_series, target_horizon_minutes=5):
    print("\n--- Preparing Exact Portfolio Returns (Risk Parity + Veto) ---")
    
    all_closes = {}
    for stock in beta_map.keys():
        df = data_mod.get_data(stock, start_date, end_date, api)
        if df is not None and not df.empty:
            all_closes[stock] = df['close']
            
    if not all_closes:
        return None
        
    portfolio_prices = pd.DataFrame(all_closes).ffill().bfill()
    
    # 1. Risk Parity: 30-day rolling volatility (using daily resampled data)
    daily_prices = portfolio_prices.resample('D').last().dropna(how='all')
    daily_returns = daily_prices.pct_change()
    daily_vol = daily_returns.rolling(window=30).std()
    
    # Inverse volatility weights
    epsilon = 1e-8
    inv_vol_weights = 1.0 / (daily_vol + epsilon)
    
    # Convert index to dates for reliable mapping
    inv_vol_weights.index = inv_vol_weights.index.date
    dates_series = pd.Series(portfolio_prices.index.date, index=portfolio_prices.index)
    
    # Map the daily weights to the 1-minute index
    minute_weights = pd.DataFrame(index=portfolio_prices.index)
    for col in inv_vol_weights.columns:
        minute_weights[col] = dates_series.map(inv_vol_weights[col])
        
    # Forward fill intra-day and weekends (leaving the first 30 days as NaN)
    minute_weights.ffill(inplace=True)
    
    # 2. Idiosyncratic Veto
    # 1-minute returns
    stock_returns_1m = portfolio_prices.pct_change()
    etf_returns_1m = etf_closes_series.pct_change()
    
    # Calculate 60-minute rolling mean of residuals
    keep_mask = pd.DataFrame(True, index=portfolio_prices.index, columns=portfolio_prices.columns)
    for stock, beta in beta_map.items():
        if stock in stock_returns_1m.columns:
            residual_1m = stock_returns_1m[stock] - (beta * etf_returns_1m)
            rolling_residual = residual_1m.rolling(window=60).mean()
            keep_mask[stock] = rolling_residual >= -0.0005
            
    # Apply veto mask (set vetoed weights to 0)
    minute_weights = minute_weights.where(keep_mask, 0.0)
    
    # Normalize weights row-wise so they sum to 1.0
    row_sums = minute_weights.sum(axis=1)
    # Avoid division by zero if all stocks are vetoed or missing weights
    normalized_weights = minute_weights.div(row_sums.replace(0, np.nan), axis=0).fillna(0.0)
    
    # Export the weights for user debugging and inspection
    os.makedirs("results", exist_ok=True)
    normalized_weights.to_csv("results/risk_parity_weights.csv")
    
    # 3. Create exact_y_true target array
    # Future simple returns of the stocks
    future_simple_returns = (portfolio_prices.shift(-target_horizon_minutes) / portfolio_prices) - 1
    future_percentage_returns = future_simple_returns * 100
    
    # Multiply normalized weights by future returns and sum across the row
    exact_y_true = (normalized_weights * future_percentage_returns).sum(axis=1)
    
    # Nullify overnight targets
    dates = portfolio_prices.index.date
    target_dates = pd.Series(dates, index=portfolio_prices.index).shift(-target_horizon_minutes)
    crosses_overnight = dates != target_dates
    exact_y_true.loc[crosses_overnight] = 0.0
    
    # Drop the first 30 days of targets which are populated with 0.0s because of the 30-day volatility calculation
    # We do this by slicing off the first 30 trading days
    unique_dates = pd.Series(dates).unique()
    if len(unique_dates) > 30:
        day_30_date = unique_dates[30]
        exact_y_true = exact_y_true[exact_y_true.index.date >= day_30_date]
        normalized_weights = normalized_weights[normalized_weights.index.date >= day_30_date]
    
    exact_y_true.to_csv("./results/exact_y_true.csv")
    return exact_y_true, normalized_weights


# ==========================================
# PHASE 3: MODEL ARCHITECTURE
# ==========================================

class SoftThreshold(Layer):
    def __init__(self, dead_zone=0.30, **kwargs):
        super().__init__(**kwargs)
        self.dead_zone = dead_zone

    def call(self, inputs):
        # Sigmoid Gate: smoothly (but steeply) snaps values below dead_zone to 0, 
        # while passing values above dead_zone mostly unchanged.
        gate = tf.sigmoid(100.0 * (tf.abs(inputs) - self.dead_zone))
        return inputs * gate
        
    def get_config(self):
        config = super().get_config()
        config.update({"dead_zone": self.dead_zone})
        return config

def differentiable_sharpe_loss(transaction_cost=0.04, target_horizon=5, penalty_weight=None):
    def sharpe_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        # Unpack y_true
        target_returns = y_true[:, :, 0:1]
        component_weights = y_true[:, :, 1:]
        
        # Downsample to target_horizon intervals
        target_returns_ds = target_returns[:, ::target_horizon, :]
        component_weights_ds = component_weights[:, ::target_horizon, :]
        y_pred_ds = y_pred[:, ::target_horizon, :]
        
        # Calculate true component position
        portfolio_position = y_pred_ds * component_weights_ds
        
        # Calculate Turnover on downsampled sequence
        zero_pad = tf.zeros_like(portfolio_position[:, 0:1, :])
        portfolio_position_shifted = tf.concat([zero_pad, portfolio_position[:, :-1, :]], axis=1)
        turnover = tf.reduce_sum(tf.abs(portfolio_position - portfolio_position_shifted), axis=-1, keepdims=True)
        
        # Calculate continuous Net PnL
        gross_pnl = y_pred_ds * target_returns_ds
        net_pnl = gross_pnl - (turnover * transaction_cost)
        
        if penalty_weight is not None:
            net_pnl = net_pnl - (turnover * penalty_weight)
        
        # Sharpe Ratio Calculation
        mean_pnl = tf.reduce_mean(net_pnl, axis=1)
        std_pnl = tf.math.reduce_std(net_pnl, axis=1) + 1e-8
        sharpe = mean_pnl / std_pnl
        
        return -tf.reduce_mean(sharpe)
    return sharpe_loss

def create_seq2seq_chunks(features, targets, chunk_size=390, step_size=5):
    total_windows = (len(features) - chunk_size) // step_size + 1
    if total_windows <= 0:
        return np.array([]), np.array([])
        
    # Vectorized X chunks
    shape_X = (total_windows, chunk_size, features.shape[1])
    strides_X = (features.strides[0] * step_size, features.strides[0], features.strides[1])
    X_chunks = np.lib.stride_tricks.as_strided(features, shape=shape_X, strides=strides_X)
    
    # Vectorized y chunks (targets is now 2D: returns + weights)
    shape_y = (total_windows, chunk_size, targets.shape[1])
    strides_y = (targets.strides[0] * step_size, targets.strides[0], targets.strides[1])
    y_chunks = np.lib.stride_tricks.as_strided(targets, shape=shape_y, strides=strides_y)
    
    return np.copy(X_chunks), np.copy(y_chunks)

def build_and_train_lstm(train_df:pd.DataFrame, val_df:pd.DataFrame, train_targets:pd.DataFrame, val_targets:pd.DataFrame, seed:int, look_back:int=390, target_horizon:int=5, transaction_cost:float=0.04):
    print("\n--- Training LSTM on Damped ETF Signal ---")
    X_train_raw = train_df.drop(["target"], axis=1, errors='ignore').values
    y_train_raw = train_targets.values
    
    X_val_raw = val_df.drop(["target"], axis=1, errors='ignore').values
    y_val_raw = val_targets.values
    
    # Scale only features
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    
    # Seq2Seq contiguous batching
    chunk_size = look_back
    X_train, y_train = create_seq2seq_chunks(X_train_scaled, y_train_raw, chunk_size=chunk_size, step_size=target_horizon)
    X_val, y_val = create_seq2seq_chunks(X_val_scaled, y_val_raw, chunk_size=chunk_size, step_size=target_horizon)

    if len(X_train) == 0 or len(X_val) == 0:
        print("Not enough data to create chunks. Exiting training.")
        return None, None, None
    
    model = Sequential()
    model.add(Input(shape=(X_train.shape[1], X_train.shape[2])))
    model.add(LSTM(
        units=64, #16
        return_sequences=True, 
        #recurrent_dropout=0.2,
        #kernel_regularizer=tf.keras.regularizers.l2(1e-3),
    ))
    #model.add(Dropout(0.3))
    model.add(TimeDistributed(Dense(units=1, activation='tanh')))
    model.add(SoftThreshold(dead_zone=0.10))
    
    epochs = 25 #50
    batch_size = 256
    steps_per_epoch = max(1, len(X_train) // batch_size)
    decay_steps = steps_per_epoch * epochs

    # 2. Stabilize Training: Cosine Annealing, Gradient Clipping
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-3, 
        decay_steps=decay_steps,
        alpha=0.01
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule, clipnorm=1.0)
    
    # Annealed Turnover Penalty
    penalty_weight = tf.Variable(0.0, dtype=tf.float32, trainable=False)
    
    class TurnoverPenaltyAnnealer(Callback):
        def __init__(self, penalty_var, start_epoch=0, max_penalty=0.08, total_epochs=50, end_epoch=20):
            super().__init__()
            self.penalty_var = penalty_var
            self.start_epoch = start_epoch
            self.max_penalty = max_penalty
            self.total_epochs = total_epochs
            self.end_epoch = end_epoch

        def on_epoch_begin(self, epoch, logs=None):
            if epoch < self.start_epoch:
                new_weight = 0.0
            elif epoch >= self.end_epoch:
                new_weight = self.max_penalty
            else:
                progress = (epoch - self.start_epoch) / max(1, (self.end_epoch - self.start_epoch))
                new_weight = self.max_penalty * progress
            self.penalty_var.assign(new_weight)
    
    # Pass transaction_cost to metric by using a wrapper
    def net_pnl_metric(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        
        target_returns = y_true[:, :, 0:1]
        component_weights = y_true[:, :, 1:]
        
        y_true_ds = target_returns[:, ::target_horizon, :]
        comp_weights_ds = component_weights[:, ::target_horizon, :]
        y_pred_ds = y_pred[:, ::target_horizon, :]
        
        portfolio_position = y_pred_ds * comp_weights_ds
        
        zero_pad = tf.zeros_like(portfolio_position[:, 0:1, :])
        portfolio_position_shifted = tf.concat([zero_pad, portfolio_position[:, :-1, :]], axis=1)
        turnover = tf.reduce_sum(tf.abs(portfolio_position - portfolio_position_shifted), axis=-1, keepdims=True)
        
        gross_pnl = y_pred_ds * y_true_ds
        return tf.reduce_mean(gross_pnl - (turnover * transaction_cost))
    # Set the name so Keras logs it cleanly
    net_pnl_metric.__name__ = 'net_pnl'
    
    model.compile(
        optimizer=optimizer, 
        loss=differentiable_sharpe_loss(transaction_cost=transaction_cost, target_horizon=target_horizon, penalty_weight=penalty_weight), 
        metrics=[net_pnl_metric]
    )
    
    early_stop = EarlyStopping(
        monitor='val_net_pnl', # Monitor the actual money
        mode='max',            # We want MAXIMUM profit, not minimum loss
        patience=25, 
        restore_best_weights=True,
        verbose=1
    )
    
    class EpochLogger(Callback):
        def __init__(self, penalty_var):
            super().__init__()
            self.best_epoch = 0
            self.best_val_pnl = -np.inf
            self.penalty_var = penalty_var

        def on_epoch_end(self, epoch, logs=None):
            current_val_pnl = logs.get('val_net_pnl', -np.inf)
            if current_val_pnl > self.best_val_pnl:
                self.best_val_pnl = current_val_pnl
                self.best_epoch = epoch + 1

        def on_train_end(self, logs=None):
            print(f"\n--- Training Complete ---")
            print(f"Best Validation Net PnL: {self.best_val_pnl:.6f} achieved at Epoch {self.best_epoch}")
            print(f"Restoring weights from Epoch {self.best_epoch}...\n")

    # Ensure shuffle=False so time remains sequential
    model.fit(
        X_train, 
        y_train, 
        batch_size=batch_size, 
        epochs=epochs, 
        validation_data=(X_val, y_val), 
        shuffle=False, 
        verbose=0, 
        callbacks=[TurnoverPenaltyAnnealer(penalty_weight, total_epochs=epochs), EpochLogger(penalty_weight)]) # early_stop
    # Save the model
    if not os.path.exists("results/models"):
        os.makedirs("results/models")
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f"results/models/lstm_run_{timestamp}.keras"
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    return model, scaler

# ==========================================
# PHASE 4: THE "CHEAT" (EXECUTION LOGIC)
# ==========================================

def apply_hysteresis(raw_weights, delta_threshold=0.02):
    """
    Prevents portfolio jitter by only updating the position 
    if the new signal differs from the current position by > delta_threshold.
    """
    smoothed_weights = np.zeros_like(raw_weights)
    current_weight = 0.0
    
    for i in range(len(raw_weights)):
        # If the model's new prediction differs by more than 2% (0.02), update the weight
        if abs(raw_weights[i] - current_weight) >= delta_threshold:
            current_weight = raw_weights[i]
            
        smoothed_weights[i] = current_weight
        
    return smoothed_weights

def simulate(etf_features, future_targets, lstm_model, feature_scaler, transaction_cost=0.04, look_back=390, sim_points=10000, target_horizon=5):
    print(f"\n--- Starting Vectorized Simulation ({sim_points} minutes, Locked {target_horizon}m intervals) ---")
    
    # Adjust start point to have enough look_back and data
    start_idx = max(look_back, len(etf_features) - sim_points)
    end_idx = len(etf_features)
    
    # We sample every `target_horizon` to simulate locking the portfolio
    test_indices = np.arange(start_idx, end_idx, target_horizon)
    num_samples = len(test_indices)
    
    print(f"Simulating from index {start_idx} to {end_idx} (evaluating {num_samples} trades...)")
    
    if num_samples <= 0:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
    
    # Pre-scale all required features at once
    raw_features = etf_features.iloc[start_idx - look_back : end_idx].drop(["target"], axis=1, errors='ignore').values
    scaled_features = feature_scaler.transform(raw_features)
    
    # Generate sliding windows using NumPy strides for speed
    total_possible_windows = end_idx - start_idx
    shape = (total_possible_windows, look_back, scaled_features.shape[1])
    strides = (scaled_features.strides[0], scaled_features.strides[0], scaled_features.strides[1])
    all_sequences = np.lib.stride_tricks.as_strided(scaled_features, shape=shape, strides=strides)
    
    # Select only the sequences that align with our locking interval
    relative_indices = test_indices - start_idx
    sequences = all_sequences[relative_indices]
    
    # Batch Predict all sequences at once
    print("Running batch prediction on GPU/CPU...")
    prediction_sequences = lstm_model.predict(sequences, batch_size=1024, verbose=0)
    
    # Extract the final step prediction for each window
    probs = prediction_sequences[:, -1, 0]
    
    # Hard cap: force math dust (< 0.02) to absolute zero before execution
    probs = np.where(np.abs(probs) < 0.02, 0.0, probs)
    
    # Target weights are directly output from the model's SoftThreshold layer
    # Apply hysteresis to prevent top-level model twitching
    target_weights = apply_hysteresis(probs, delta_threshold=0.05)
    
    # Extract future returns and component weights from future_targets (aligned with test_indices - 1)
    exact_targets_test_set = future_targets.iloc[test_indices - 1].values
    exact_y_true_test_set = exact_targets_test_set[:, 0]
    component_weights_test_set = exact_targets_test_set[:, 1:]
    
    timestamps = etf_features.index[test_indices - 1].values
    
    # Calculate true component-level positions
    # portfolio_position: (num_samples, 30)
    portfolio_position = target_weights[:, np.newaxis] * component_weights_test_set
    
    # Vectorized continuous gross returns calculation
    gross_returns = target_weights * exact_y_true_test_set
    
    # Component-level Turnover calculation
    prev_position = np.roll(portfolio_position, 1, axis=0)
    prev_position[0, :] = 0.0 # Assume we start flat
    
    # Turnover is sum of absolute changes across all components
    turnover = np.sum(np.abs(portfolio_position - prev_position), axis=1)
    
    # Net PnL calculation
    net_returns = gross_returns - (turnover * transaction_cost)
    
    return probs, target_weights, net_returns, exact_y_true_test_set, component_weights_test_set, timestamps

def calculate_performance_metrics(results, actual_returns, ground_truths, transaction_cost=0.04):
    """
    Computes ETF Signal Precision and Portfolio Execution Metrics for Longs and Shorts.
    """
    long_mask = (results == "long")
    short_mask = (results == "short")
    
    total_longs = np.sum(long_mask)
    total_shorts = np.sum(short_mask)
    total_trades = total_longs + total_shorts
    
    # --- ETF Signal Metrics ---
    # Define a "True UP" as the ETF return exceeding the transaction cost
    actual_etf_up_mask = (ground_truths > transaction_cost)
    actual_etf_down_mask = (ground_truths < -transaction_cost)
    
    correct_etf_longs = np.sum(long_mask & actual_etf_up_mask)
    correct_etf_shorts = np.sum(short_mask & actual_etf_down_mask)
    
    if total_trades > 0:
        etf_precision = (correct_etf_longs + correct_etf_shorts) / total_trades
    else:
        etf_precision = 0
        
    total_etf_directional = np.sum(actual_etf_up_mask) + np.sum(actual_etf_down_mask)
    if total_etf_directional > 0:
        etf_recall = (correct_etf_longs + correct_etf_shorts) / total_etf_directional
    else:
        etf_recall = 0

    # --- Portfolio Execution Metrics ---
    # 1. Convert string signals to numeric positions
    position_map = {"long": 1, "short": -1, "neutral": 0}
    positions = np.array([position_map[res] for res in results])
    
    total_longs = np.sum(positions == 1)
    total_shorts = np.sum(positions == -1)
    
    # 2. Calculate Position Changes (Turnover)
    # Shift positions by 1 to compare current minute to previous minute
    prev_positions = np.roll(positions, 1)
    prev_positions[0] = 0 # Assume we start flat
    
    # A change from 0 to 1 is 1 trade. A change from 1 to -1 is 2 trades (short to close, short to open).
    position_changes = np.abs(positions - prev_positions)
    
    # 3. Calculate Vectorized Net Returns
    # Gross Return = Direction * Market Return
    # Friction = Turnover * Transaction Cost
    gross_returns = positions * actual_returns
    friction = position_changes * transaction_cost
    
    # This array represents the true minute-by-minute PnL of the strategy
    net_returns_array = gross_returns - friction
    
    # 4. Filter for active market exposure to calculate win rates
    # We only care about returns when we are actually in a position OR paying a fee to exit
    active_mask = (positions != 0) | (position_changes != 0)
    all_net_returns = net_returns_array[active_mask]
    
    if len(all_net_returns) > 0:
        wins = all_net_returns[all_net_returns > 0]
        losses = all_net_returns[all_net_returns <= 0]
        
        win_rate = len(wins) / len(all_net_returns)
        loss_rate = 1 - win_rate
        avg_win = np.mean(wins) if len(wins) > 0 else 0
        avg_loss = abs(np.mean(losses)) if len(losses) > 0 else 0
        
        expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)
    else:
        win_rate = avg_win = avg_loss = expectancy = 0
        
    return {
        "etf_precision": etf_precision, # Assuming you kept this from your original script
        "etf_recall": etf_recall,       # Assuming you kept this from your original script
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "total_longs": total_longs,
        "total_shorts": total_shorts,
        "all_net_returns": all_net_returns
    }


def run_monte_carlo_permutation_test(actual_target_weights, exact_y_true_test_set, component_weights_test_set, transaction_cost=0.04, num_permutations=1000, plot=True):
    print(f"\n--- Running Continuous Monte Carlo Permutation Test (N={num_permutations}) ---")
    
    total_periods = len(actual_target_weights)
    
    if np.sum(np.abs(actual_target_weights)) == 0:
        print("Model generated zero active weights. Skipping Monte Carlo test.")
        return
        
    # Calculate actual metrics
    # portfolio_position: (num_samples, 30)
    actual_portfolio_position = actual_target_weights[:, np.newaxis] * component_weights_test_set
    
    actual_gross_returns = actual_target_weights * exact_y_true_test_set
    
    # Component-level Turnover calculation
    actual_prev_pos = np.roll(actual_portfolio_position, 1, axis=0)
    actual_prev_pos[0, :] = 0.0
    actual_turnover_array = np.sum(np.abs(actual_portfolio_position - actual_prev_pos), axis=1)
    
    actual_net_returns = actual_gross_returns - (actual_turnover_array * transaction_cost)
    
    actual_active_mask = (actual_target_weights != 0) | (actual_turnover_array != 0)
    active_net_returns = actual_net_returns[actual_active_mask]
    
    actual_total_return = np.sum(active_net_returns)
    wins = active_net_returns[active_net_returns > 0]
    losses = active_net_returns[active_net_returns <= 0]
    
    actual_win_rate = len(wins) / len(active_net_returns) if len(active_net_returns) > 0 else 0
    avg_win = np.mean(wins) if len(wins) > 0 else 0
    avg_loss = abs(np.mean(losses)) if len(losses) > 0 else 0
    actual_expectancy = (actual_win_rate * avg_win) - ((1 - actual_win_rate) * avg_loss)
    
    # Run random permutations
    random_expectancies = []
    random_total_returns = []
    random_win_rates = []
    
    print("Simulating random continuous permutations...")
    for _ in range(num_permutations):
        # Shuffle the continuous weights
        rand_weights = np.random.permutation(actual_target_weights)
        
        # Calculate random portfolio positions
        rand_portfolio_position = rand_weights[:, np.newaxis] * component_weights_test_set
        
        # Recalculate metrics based on shuffled weights sequence
        rand_gross_returns = rand_weights * exact_y_true_test_set
        
        rand_prev_pos = np.roll(rand_portfolio_position, 1, axis=0)
        rand_prev_pos[0, :] = 0.0
        rand_turnover_array = np.sum(np.abs(rand_portfolio_position - rand_prev_pos), axis=1)
        
        rand_net_returns_array = rand_gross_returns - (rand_turnover_array * transaction_cost)
        
        rand_active_mask = (rand_weights != 0) | (rand_turnover_array != 0)
        active_rand_returns = rand_net_returns_array[rand_active_mask]
        
        rand_total_return = np.sum(active_rand_returns)
        rand_wins = active_rand_returns[active_rand_returns > 0]
        rand_losses = active_rand_returns[active_rand_returns <= 0]
        
        rand_win_rate = len(rand_wins) / len(active_rand_returns) if len(active_rand_returns) > 0 else 0
        rand_avg_win = np.mean(rand_wins) if len(rand_wins) > 0 else 0
        rand_avg_loss = abs(np.mean(rand_losses)) if len(rand_losses) > 0 else 0
        rand_expectancy = (rand_win_rate * rand_avg_win) - ((1 - rand_win_rate) * rand_avg_loss)
        
        random_expectancies.append(rand_expectancy)
        random_total_returns.append(rand_total_return)
        random_win_rates.append(rand_win_rate)
        
    random_expectancies = np.array(random_expectancies)
    random_total_returns = np.array(random_total_returns)
    random_win_rates = np.array(random_win_rates)
    
    # Calculate p-values (proportion of randoms that beat or equal the actual strategy)
    p_val_expectancy = np.sum(random_expectancies >= actual_expectancy) / num_permutations
    p_val_total_return = np.sum(random_total_returns >= actual_total_return) / num_permutations
    p_val_win_rate = np.sum(random_win_rates >= actual_win_rate) / num_permutations
    
    print("\n" + "="*45)
    print("    MONTE CARLO PERMUTATION TEST RESULTS")
    print("="*45)
    print(f"Simulations:       {num_permutations}")
    print(f"Total Periods:     {total_periods}")
    print("-" * 45)
    print(f"Expectancy:        {actual_expectancy:.6f}")
    print(f"Random Avg Exp:    {np.mean(random_expectancies):.6f}")
    print(f"p-value (Exp):     {p_val_expectancy:.4f} " + ("(Significant!)" if p_val_expectancy < 0.05 else "(Not Significant)"))
    print("-" * 45)
    print(f"Total Return:      {actual_total_return:.6f}")
    print(f"Random Avg Ret:    {np.mean(random_total_returns):.6f}")
    print(f"p-value (Ret):     {p_val_total_return:.4f} " + ("(Significant!)" if p_val_total_return < 0.05 else "(Not Significant)"))
    print("-" * 45)
    print(f"Win Rate:          {actual_win_rate:.4f}")
    print(f"Random Avg Win%:   {np.mean(random_win_rates):.4f}")
    print(f"p-value (Win%):    {p_val_win_rate:.4f} " + ("(Significant!)" if p_val_win_rate < 0.05 else "(Not Significant)"))
    print("="*45)
    
    if plot:
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            fig.suptitle(f"Monte Carlo Permutation Test (N={num_permutations})", fontsize=16)
            
            # Expectancy Plot
            bins_exp = np.linspace(min(random_expectancies.min(), actual_expectancy), max(random_expectancies.max(), actual_expectancy), 50)
            axes[0].hist(random_expectancies, bins=bins_exp, color='skyblue', edgecolor='black', alpha=0.7, rwidth=1.0)
            axes[0].axvline(actual_expectancy, color='red', linestyle='dashed', linewidth=2, label=f'Actual: {actual_expectancy:.6f}\np={p_val_expectancy:.4f}')
            axes[0].set_title("Expectancy Distribution")
            axes[0].legend()
            
            # Total Return Plot
            bins_ret = np.linspace(min(random_total_returns.min(), actual_total_return), max(random_total_returns.max(), actual_total_return), 50)
            axes[1].hist(random_total_returns, bins=bins_ret, color='lightgreen', edgecolor='black', alpha=0.7, rwidth=1.0)
            axes[1].axvline(actual_total_return, color='red', linestyle='dashed', linewidth=2, label=f'Actual: {actual_total_return:.6f}\np={p_val_total_return:.4f}')
            axes[1].set_title("Total Return Distribution")
            axes[1].legend()
            
            # Win Rate Plot
            bins_win = np.linspace(min(random_win_rates.min(), actual_win_rate), max(random_win_rates.max(), actual_win_rate), 50)
            axes[2].hist(random_win_rates, bins=bins_win, color='salmon', edgecolor='black', alpha=0.7, rwidth=1.0)
            axes[2].axvline(actual_win_rate, color='red', linestyle='dashed', linewidth=2, label=f'Actual: {actual_win_rate:.4f}\np={p_val_win_rate:.4f}')
            axes[2].set_title("Win Rate Distribution")
            axes[2].legend()
            
            plt.tight_layout()
            plt.savefig("./results/monte_carlo_results.png")
            print("Saved Monte Carlo plot to 'monte_carlo_results.png'")
            # plt.show() # Uncomment to block execution and show plot
        except ImportError:
            print("matplotlib is not installed. Plotting skipped.")

def summary(probs, target_weights, net_returns_array, exact_y_true, component_weights, timestamps=None, transaction_cost=0.04, target_horizon=5):
    """
    Consolidated summary of continuous simulation performance.
    """
    total_periods = len(target_weights)
    
    # Calculate true component-level positions
    portfolio_position = target_weights[:, np.newaxis] * component_weights
    
    # Component-level Turnover calculation
    prev_position = np.roll(portfolio_position, 1, axis=0)
    prev_position[0, :] = 0.0 # Assume we start flat
    total_turnover = np.sum(np.sum(np.abs(portfolio_position - prev_position), axis=1))
    
    # Re-calculate individual turnover array for active_mask
    turnover_array = np.sum(np.abs(portfolio_position - prev_position), axis=1)

    # Directional Stats
    long_mask = (target_weights > 0)
    short_mask = (target_weights < 0)
    neutral_mask = (target_weights == 0)
    
    pct_long = np.sum(long_mask) / total_periods * 100
    pct_short = np.sum(short_mask) / total_periods * 100
    pct_neutral = np.sum(neutral_mask) / total_periods * 100
    
    avg_weight_long = np.mean(target_weights[long_mask]) if np.any(long_mask) else 0
    avg_weight_short = np.mean(target_weights[short_mask]) if np.any(short_mask) else 0
    
    # Profitability Metrics
    gross_returns_array = target_weights * exact_y_true
    transaction_costs_array = turnover_array * transaction_cost
    
    gross_pnl = np.sum(gross_returns_array)
    total_costs = np.sum(transaction_costs_array)
    net_pnl = np.sum(net_returns_array) # Should closely match gross_pnl - total_costs
    
    gross_pnl_long = np.sum(gross_returns_array[long_mask])
    gross_pnl_short = np.sum(gross_returns_array[short_mask])
    
    # Max Drawdown
    cumulative_returns = np.cumsum(net_returns_array)
    peak = np.maximum.accumulate(cumulative_returns)
    drawdown = cumulative_returns - peak
    max_drawdown = np.min(drawdown)
    
    # 4. Interval Metrics (Active periods only)
    active_mask = (target_weights != 0) | (turnover_array != 0)
    active_net_returns = net_returns_array[active_mask]
    
    if len(active_net_returns) > 0:
        wins = active_net_returns[active_net_returns > 0]
        losses = active_net_returns[active_net_returns <= 0]
        
        win_rate = len(wins) / len(active_net_returns)
        avg_win = np.mean(wins) if len(wins) > 0 else 0
        avg_loss = abs(np.mean(losses)) if len(losses) > 0 else 0
        expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
    else:
        win_rate = avg_win = avg_loss = expectancy = 0
        
    if np.std(net_returns_array) > 0:
        periods_per_day = 390 / target_horizon
        annualized_sharpe = np.sqrt(252 * periods_per_day) * (np.mean(net_returns_array) / np.std(net_returns_array))
    else:
        annualized_sharpe = 0.0
    
    print("\n" + "="*40)
    print("       CONTINUOUS SIMULATION SUMMARY")
    print("="*40)
    print(f"Total Periods:    {total_periods:,}")
    print(f"Target Horizon:   {target_horizon} Minutes")
    print("-" * 40)
    print("   --- PROFITABILITY ---")
    print(f"Gross PnL:        {gross_pnl:+.6f}")
    print(f"Transaction Fees: {-total_costs:+.6f}")
    print(f"Net PnL:          {net_pnl:+.6f}")
    print("-" * 40)
    print("   --- DIRECTIONAL EXPOSURE ---")
    print(f"Time Long:        {pct_long:5.1f}% (Avg Wgt: {avg_weight_long:6.4f})")
    print(f"Time Short:       {pct_short:5.1f}% (Avg Wgt: {avg_weight_short:6.4f})")
    print(f"Time Neutral:     {pct_neutral:5.1f}%")
    print(f"Gross PnL Long:   {gross_pnl_long:+.6f}")
    print(f"Gross PnL Short:  {gross_pnl_short:+.6f}")
    print("-" * 40)
    print("   --- RISK & FRICTION ---")
    print(f"Ann. Sharpe:      {annualized_sharpe:.4f}")
    print(f"Max Drawdown:     {max_drawdown:.6f}")
    print(f"Total Turnover:   {total_turnover:,.2f} (Sum of |Δw|)")
    print("-" * 40)
    print("   --- INTERVAL METRICS (5-Min) ---")
    print(f"Interval Win Rate:{win_rate*100:6.2f}% (Active periods only)")
    print(f"Expectancy:       {expectancy:.6f}")
    print("="*40)

    if timestamps is not None and np.sum(active_mask) > 0:
        print("\n--- Saving Signals Log to CSV ---")
        change_mask = (turnover_array != 0)
        trade_indices = np.where(change_mask)[0]
        
        trades_data = {
            "Timestamp": timestamps[trade_indices],
            "Executed_Weight": target_weights[trade_indices],
            "Raw_Model_Output": probs[trade_indices],
            "Index_Return": exact_y_true[trade_indices],
            "Net_PnL": net_returns_array[trade_indices]
        }
        df_trades = pd.DataFrame(trades_data)
        
        os.makedirs("results", exist_ok=True)
        csv_path = "results/last_run_trades.csv"
        df_trades.to_csv(csv_path, index=False, float_format='%.6f')
        print(f"Saved {len(trade_indices)} portfolio changes to {csv_path}")

def run_pipeline(seed: int = 42) -> np.ndarray:
    print(f"Starting pipeline with seed {seed}...")
    set_seeds(seed)

    # Tiingo does not provide an ETF holdings API endpoint. 
    # SOXL tracks the ICE Semiconductor Index (ICESEMI) which consists of the 30 largest US-listed semiconductor companies.
    # We define these 30 components here.
    soxl_holdings = [
        "NVDA", "AVGO", "AMD", "QCOM", "TXN", "AMAT", "MU", "INTC", "LRCX", "ADI", 
        "KLAC", "NXPI", "MRVL", "ARM", "ON", "MCHP", "MPWR", "SWKS", "QRVO", "STM", 
        "TER", "WDC", "ENTG", "LSCC", "POWI", "RMBS", "ALGM", "CRUS", "SLAB", "SYNA"
    ]

    SOURCE_ETF = "SOXL"
    API = "alpaca"
    POTENTIAL_TARGETS = soxl_holdings
    TARGET_HORIZON = 5 # 15
    TRANSACTION_COST = 0.04 # Encompasses spread, exchange fees, and slippage

    START_DATE = "2024-04-26"  # e.g., "2022-01-01"
    END_DATE = "2026-04-26"    # e.g., "2024-01-01"

    if END_DATE is None:
        END_DATE = pd.Timestamp.now().strftime('%Y-%m-%d')
    if START_DATE is None:
        START_DATE = (pd.to_datetime(END_DATE) - pd.Timedelta(days=730)).strftime('%Y-%m-%d')

    
    # Select High Beta Stocks
    beta_map = get_high_beta_targets(SOURCE_ETF, POTENTIAL_TARGETS, API, START_DATE, END_DATE)
    
    if not beta_map:
        print("No high beta stocks found. Strategy cannot amplify.")
    else:

        # Prepare Source Data
        etf_data = prepare_etf_data(SOURCE_ETF, API, START_DATE, END_DATE, market_ticker="QQQ", target_horizon_minutes=TARGET_HORIZON)
        
        # Prepare Target Portfolio Returns
        
        all_closes = {}
        for stock in beta_map.keys():
            df = data_mod.get_data(stock, START_DATE, END_DATE, API)
            if df is not None and not df.empty:
                all_closes[stock] = df['close']
                
        all_closes_df = pd.DataFrame(all_closes).ffill().bfill()
        
        etf_raw = data_mod.get_data(SOURCE_ETF, START_DATE, END_DATE, API)
        etf_closes_series = etf_raw['close'] if etf_raw is not None and not etf_raw.empty else None

        if all_closes_df.empty or etf_closes_series is None:
            print("Could not fetch portfolio returns. Exiting.")
            return np.array([])

        portfolio_future_returns, portfolio_weights = prepare_exact_portfolio_returns(beta_map, API, START_DATE, END_DATE, etf_closes_series, target_horizon_minutes=TARGET_HORIZON)
        
        if portfolio_future_returns is None or portfolio_weights is None:
            print("Could not calculate portfolio returns. Exiting.")
            return np.array([])

        # Combine returns and weights into a single dataframe for aligned processing
        portfolio_data = pd.concat([portfolio_future_returns, portfolio_weights], axis=1)
        # Name the columns to keep track
        portfolio_data.columns = ['target_returns'] + [f'weight_{c}' for c in portfolio_weights.columns]

        # Drop NaNs created by the shift for future returns
        portfolio_data.dropna(inplace=True)

        # Align indices to ensure no mismatched dates
        common_index = etf_data.index.intersection(portfolio_data.index)
        etf_data = etf_data.loc[common_index]
        portfolio_data = portfolio_data.loc[common_index]
        
        # Define Look Back and Embargo for Purged Walk-Forward
        LOOK_BACK = 390 # Full day sequence for Seq2Seq
        EMBARGO_SIZE = LOOK_BACK + TARGET_HORIZON
        
        # 80% for training, 20% simulation
        split_idx = int(len(etf_data) * 0.8)
        
        # Implement Embargo between Train/Val and Test
        train_val_end = split_idx - EMBARGO_SIZE
        train_val_data = etf_data.iloc[:train_val_end]
                
        # Further split the 80% into Train (85%) and Val (15%)
        val_split_idx = int(len(train_val_data) * 0.85)
        
        # Implement Embargo between Train and Val
        train_end = val_split_idx - EMBARGO_SIZE
        train_df = train_val_data.iloc[:train_end]
        val_df = train_val_data.iloc[val_split_idx:]        
        test_df = etf_data.iloc[split_idx:]
        
        train_val_targets = portfolio_data.iloc[:train_val_end]
        train_targets = train_val_targets.iloc[:train_end]
        val_targets = train_val_targets.iloc[val_split_idx:]
        test_targets = portfolio_data.iloc[split_idx:]

        # Catch y_val
        lstm_model, feature_scaler = build_and_train_lstm(
            train_df, val_df,
            train_targets, val_targets,
            look_back=LOOK_BACK, 
            target_horizon=TARGET_HORIZON, 
            transaction_cost=TRANSACTION_COST,
            seed=seed
        )
                        
        # Simulation Loop
        probs, target_weights, net_returns_array, exact_y_true_test_set, component_weights_test_set, timestamps = simulate(
            etf_features=test_df, 
            future_targets=test_targets, # Simulate with exact custom index returns and weights
            lstm_model=lstm_model,
            feature_scaler=feature_scaler,
            transaction_cost=TRANSACTION_COST,
            look_back=LOOK_BACK,
            target_horizon=TARGET_HORIZON,
            sim_points=len(test_df)
        )
        
        # Summary Statistics
        summary(
            probs=probs, 
            target_weights=target_weights,
            net_returns_array=net_returns_array,
            exact_y_true=exact_y_true_test_set,
            component_weights=component_weights_test_set,
            timestamps=timestamps,
            transaction_cost=TRANSACTION_COST,
            target_horizon=TARGET_HORIZON
        )
        
        # Run Monte Carlo Permutation Test
        run_monte_carlo_permutation_test(
            actual_target_weights=target_weights,
            exact_y_true_test_set=exact_y_true_test_set,
            component_weights_test_set=component_weights_test_set,
            transaction_cost=TRANSACTION_COST,
            num_permutations=10000,
            plot=False # plotting disabled for automated runs
        )

        return net_returns_array

if __name__ == "__main__":
    run_pipeline()

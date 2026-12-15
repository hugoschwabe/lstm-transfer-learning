import os
import pandas as pd
import statsmodels.api as sm
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from tiingo import TiingoClient


# ==========================================
#           API KEY RETRIEVAL
# ==========================================


def get_tiingo_api_key() -> str:
    if os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                if "TIINGO_API_KEY" in line:
                    return line.split("=")[1].strip()
    return ""

def get_alpaca_api_keys() -> tuple[str, str]:
    """
    Reads Alpaca API Key ID and Secret Key from .env.
    Searches for ALPACA_API_KEY and ALPACA_SECRET_KEY at runtime.
    """
    api_key = ""
    secret_key = ""
    if os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                if "ALPACA_API_KEY=" in line:
                    api_key = line.split("=", 1)[1].strip()
                elif "ALPACA_SECRET_KEY=" in line:
                    secret_key = line.split("=", 1)[1].strip()
    return api_key, secret_key


# ==========================================
#             DATA INGESTION
# ==========================================


def get_data(ticker:str, start_date:str, end_date:str, api:str)-> pd.DataFrame:
    if api == "tiingo":
        return get_tiingo_data(ticker, start_date, end_date, get_tiingo_api_key())
    elif api == "alpaca":
        return get_alpaca_data(ticker, start_date, end_date, get_alpaca_api_keys())

def get_tiingo_data(ticker:str, start_date:str, end_date:str, api_key:str, data_dir:str="data") -> pd.DataFrame:
    """
    Fetches 1-minute intraday data from Tiingo, with smart local caching.
    Handles Tiingo's 10,000 data point limit by paginating backwards.
    """
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    filename = f"{data_dir}/{ticker}_1min.csv"
    
    # 1. Load existing cache if available
    if os.path.exists(filename):
        print(f"Loading cached data for {ticker} from {filename}")
        df_cache = pd.read_csv(filename, index_col='date', parse_dates=True)
    else:
        df_cache = pd.DataFrame()
        
    start_dt = pd.to_datetime(start_date).tz_localize('UTC') if not pd.to_datetime(start_date).tzinfo else pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date).tz_localize('UTC') if not pd.to_datetime(end_date).tzinfo else pd.to_datetime(end_date)
    
    # Adjust end_dt to the end of the day for complete fetching
    end_dt = end_dt.replace(hour=23, minute=59, second=59)
    
    # 2. Determine what date ranges are missing from the cache
    ranges_to_fetch = []
    
    if df_cache.empty:
        ranges_to_fetch.append((start_dt, end_dt))
    else:
        # Convert index to UTC to ensure consistent comparison
        if df_cache.index.tzinfo is None:
            df_cache.index = df_cache.index.tz_localize('UTC')
        else:
            df_cache.index = df_cache.index.tz_convert('UTC')
            
        cache_start = df_cache.index.min()
        cache_end = df_cache.index.max()
        
        # We need data before the cache starts
        if start_dt < cache_start:
            ranges_to_fetch.append((start_dt, cache_start))
            
        # We need data after the cache ends
        if end_dt > cache_end:
            ranges_to_fetch.append((cache_end, end_dt))
            
    # 3. Fetch missing data from Tiingo
    all_new_data = []
    if ranges_to_fetch:
        config = {
            'session': True,
            'api_key': api_key
        }
        client = TiingoClient(config)
        
        for fetch_start, fetch_end in ranges_to_fetch:
            print(f"Fetching live data for {ticker} from Tiingo: {fetch_start.strftime('%Y-%m-%d')} to {fetch_end.strftime('%Y-%m-%d')} (paginating backwards)")
            
            current_end_date = fetch_end.strftime('%Y-%m-%d %H:%M:%S')
            fetch_start_str = fetch_start.strftime('%Y-%m-%d')
            
            while True:
                try:
                    data = client.get_ticker_price(
                        ticker,
                        startDate=fetch_start_str,
                        endDate=current_end_date,
                        fmt='json',
                        frequency='1min'
                    )
                except Exception as e:
                    print(f"Could not fetch data for {ticker} from Tiingo: {e}")
                    break

                if not data:
                    break
                    
                all_new_data.extend(data)
                print(f"Fetched {len(data)} records for {ticker} ending at {current_end_date}")
                
                if len(data) < 10000:
                    break
                    
                earliest_date_in_batch = pd.to_datetime(data[0]['date'])
                next_end_date = (earliest_date_in_batch - pd.Timedelta(minutes=1)).strftime('%Y-%m-%d %H:%M:%S')
                
                if pd.to_datetime(next_end_date).tz_localize('UTC') if not pd.to_datetime(next_end_date).tzinfo else pd.to_datetime(next_end_date) < fetch_start:
                    break
                    
                current_end_date = next_end_date
                
    # 4. Merge, sort, and save back to cache
    if all_new_data:
        df_new = pd.DataFrame(all_new_data)
        df_new['date'] = pd.to_datetime(df_new['date'])
        df_new.set_index('date', inplace=True)
        if df_new.index.tzinfo is None:
            df_new.index = df_new.index.tz_localize('UTC')
        else:
            df_new.index = df_new.index.tz_convert('UTC')
        
        if not df_cache.empty:
            df_combined = pd.concat([df_cache, df_new])
        else:
            df_combined = df_new
            
        df_combined = df_combined[~df_combined.index.duplicated(keep='last')]
        df_combined.sort_index(inplace=True)
        
        df_combined.to_csv(filename)
        print(f"Saved updated master cache for {ticker} with {len(df_combined)} total records to {filename}")
        df_cache = df_combined

    if df_cache.empty:
        print(f"No data available for {ticker} for the given date range.")
        return None
        
    # 5. Return the requested slice
    mask = (df_cache.index >= start_dt) & (df_cache.index <= end_dt)
    return df_cache.loc[mask].copy()

def get_alpaca_data(ticker:str, start_date:str, end_date:str, alpaca_keys:tuple[str], data_dir:str="data/alpaca") -> pd.DataFrame:
    """
    Fetches 1-minute intraday data from Alpaca, with smart local caching.
    """
    api_key_id, secret_key = alpaca_keys
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    filename = f"{data_dir}/{ticker}_1min.csv"
    
    # 1. Load existing cache if available
    if os.path.exists(filename):
        print(f"[LOCAL CACHE] Loading cached data for {ticker} from {filename}")
        df_cache = pd.read_csv(filename, index_col='timestamp', parse_dates=True)
    else:
        df_cache = pd.DataFrame()
        
    start_dt = pd.to_datetime(start_date).tz_localize('UTC') if not pd.to_datetime(start_date).tzinfo else pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date).tz_localize('UTC') if not pd.to_datetime(end_date).tzinfo else pd.to_datetime(end_date)
    
    # Snap start_dt forward to Monday if it's a weekend
    if start_dt.weekday() >= 5:
        start_dt = (start_dt + pd.Timedelta(days=7 - start_dt.weekday())).normalize()

    # Adjust end_dt to the end of the day for complete fetching
    end_dt = end_dt.replace(hour=23, minute=59, second=59)
    
    # Snap end_dt backward to Friday if it's a weekend
    if end_dt.weekday() >= 5:
        end_dt = (end_dt - pd.Timedelta(days=end_dt.weekday() - 4)).replace(hour=23, minute=59, second=59)
    
    # SIP 15-minute delay logic & Weekends: Cap end_dt to the end of the last business day.
    # This prevents querying empty weekends and avoids the 15-minute real-time delay.
    now_utc = pd.Timestamp.utcnow()
    # If it's early UTC (before 00:15), the previous day hasn't fully settled past the 15 min delay
    if now_utc.hour == 0 and now_utc.minute < 15:
        ref_time = now_utc - pd.Timedelta(days=1)
    else:
        ref_time = now_utc
        
    max_end_dt = (ref_time.normalize() - pd.offsets.BDay(1)).replace(hour=23, minute=59, second=59)
        
    end_dt = min(end_dt, max_end_dt)
    
    # 2. Determine what date ranges are missing from the cache
    ranges_to_fetch = []
    
    if df_cache.empty:
        ranges_to_fetch.append((start_dt, end_dt))
    else:
        if df_cache.index.tzinfo is None:
            df_cache.index = df_cache.index.tz_localize('UTC')
        else:
            df_cache.index = df_cache.index.tz_convert('UTC')
            
        cache_start = df_cache.index.min()
        cache_end = df_cache.index.max()
        
        # We need data before the cache starts
        if start_dt.normalize() < cache_start.normalize():
            ranges_to_fetch.append((start_dt, cache_start.normalize() - pd.Timedelta(seconds=1)))
            
        # We need data after the cache ends
        # Only compare dates so we don't query empty after-hours repeatedly
        if end_dt.normalize() > cache_end.normalize():
            next_day_start = cache_end.normalize() + pd.Timedelta(days=1)
            ranges_to_fetch.append((next_day_start, end_dt))
            
    # 3. Fetch missing data from Alpaca
    all_new_data = []
    if ranges_to_fetch:
        client = StockHistoricalDataClient(api_key_id, secret_key)
        
        for fetch_start, fetch_end in ranges_to_fetch:
            print(f"[ALPACA API] Fetching historic data for {ticker} from Alpaca: {fetch_start.strftime('%Y-%m-%d')} to {fetch_end.strftime('%Y-%m-%d')}")
            
            try:
                request_params = StockBarsRequest(
                    symbol_or_symbols=ticker,
                    timeframe=TimeFrame.Minute,
                    start=fetch_start,
                    end=fetch_end,
                    adjustment='raw'
                )
                bars = client.get_stock_bars(request_params).df
                if not bars.empty:
                    # Alpaca returns a MultiIndex (symbol, timestamp) dataframe
                    bars.reset_index(level='symbol', drop=True, inplace=True)
                    all_new_data.append(bars)
            except Exception as e:
                print(f"Could not fetch data for {ticker} from Alpaca: {e}")
                
    # 4. Merge, sort, and save back to cache
    if all_new_data:
        df_new = pd.concat(all_new_data)
        if df_new.index.tzinfo is None:
            df_new.index = df_new.index.tz_localize('UTC')
            
        # Resample to 1min intraday to fix sparse data (0 volume minutes)
        df_new = df_new.tz_convert('US/Eastern')
        
        # 1. Filter out extended hours data
        df_new = df_new.between_time('09:30', '15:59')
        
        def resample_day(group):
            if group.empty: return group
            
            # 2. Generate a strict date range for this specific day from 09:30 to 15:59
            current_date = group.index[0].date()
            start_time = pd.Timestamp(current_date).replace(hour=9, minute=30).tz_localize('US/Eastern')
            end_time = pd.Timestamp(current_date).replace(hour=15, minute=59).tz_localize('US/Eastern')
            target_index = pd.date_range(start=start_time, end=end_time, freq='1min')
            
            # 3. Reindex to the strict 390-minute grid
            resampled = group.reindex(target_index)
            resampled.index.name = 'timestamp'
            
            # 4. Fill missing values
            if 'close' in resampled.columns:
                # Forward fill, then backward fill for late opens
                resampled['close'] = resampled['close'].ffill().bfill()
                for col in ['open', 'high', 'low']:
                    if col in resampled.columns:
                        resampled[col] = resampled[col].fillna(resampled['close'])
            if 'volume' in resampled.columns:
                resampled['volume'] = resampled['volume'].fillna(0)
            if 'trade_count' in resampled.columns:
                resampled['trade_count'] = resampled['trade_count'].fillna(0)
            if 'vwap' in resampled.columns:
                resampled['vwap'] = resampled['vwap'].fillna(resampled['close'])
            return resampled
            
        df_new = df_new.groupby(df_new.index.date).apply(resample_day)
        if isinstance(df_new.index, pd.MultiIndex):
            df_new.reset_index(level=0, drop=True, inplace=True)
            
        df_new = df_new.tz_convert('UTC')
        
        if not df_cache.empty:
            df_combined = pd.concat([df_cache, df_new])
        else:
            df_combined = df_new
            
        df_combined = df_combined[~df_combined.index.duplicated(keep='last')]
        df_combined.sort_index(inplace=True)
        
        df_combined.to_csv(filename)
        print(f"[LOCAL CACHE] Saved updated master cache for {ticker} with {len(df_combined)} total records to {filename}")
        df_cache = df_combined

    if df_cache.empty:
        print(f"No data available for {ticker} for the given date range.")
        return None
        
    # 5. Return the requested slice
    mask = (df_cache.index >= start_dt) & (df_cache.index <= end_dt)
    return df_cache.loc[mask].copy()


# ==========================================
#            DATA PROCESSING
# ==========================================


def get_beta_data(etf_ticker:str, stock_tickers:list[str], start_date:str, end_date:str, api:str):
    all_closes = {}
    etf_data = get_data(etf_ticker, start_date, end_date, api)
    if etf_data is not None and not etf_data.empty:
        all_closes[etf_ticker] = etf_data['close']
    else:
        print(f"Could not fetch data for ETF {etf_ticker}. Aborting beta calculation.")
        return pd.DataFrame()

    # Fetch stock data
    for stock in stock_tickers:
        stock_data = get_data(stock, start_date, end_date, api)
        if stock_data is not None and not stock_data.empty:
            all_closes[stock] = stock_data['close']
    
    # Combine all close prices into a single DataFrame, aligning by index
    return pd.DataFrame(all_closes).ffill().bfill() # Forward and back fill to handle missing values


def calculate_dimson_beta(price_df, stock_ticker, etf_ticker, lags=10, leads=2):
    """
    Calculates the Dimson Asynchronous Beta for 1-minute data.
    Captures lead-lag effects between stock and ETF.
    """
    # 1. Calculate 1-minute percentage returns
    returns = price_df[[stock_ticker, etf_ticker]].pct_change()
    
    # 2. Build the independent variables (X) with shifted ETF returns
    X = pd.DataFrame(index=returns.index)
    
    for i in range(-lags, leads + 1):
        if i < 0:
            col_name = f'ETF_lag_{abs(i)}'
        elif i > 0:
            col_name = f'ETF_lead_{i}'
        else:
            col_name = 'ETF_sync'
            
        X[col_name] = returns[etf_ticker].shift(i)
    
    # 3. Align the dependent variable (Y) and drop rows with NaN values from shifting
    data = pd.concat([returns[stock_ticker].rename('Y'), X], axis=1).dropna()
    
    if data.empty:
        return 0.0, None
        
    Y = data['Y']
    X_clean = data.drop(columns=['Y'])
    
    # 4. Add a constant (alpha) for the regression
    X_clean = sm.add_constant(X_clean)
    
    # 5. Fit the Ordinary Least Squares (OLS) Regression
    try:
        model = sm.OLS(Y, X_clean).fit()
        # 6. Extract results: Dimson Beta is the sum of all ETF coefficients
        coefficients = model.params.drop('const')
        dimson_beta = coefficients.sum()
        return dimson_beta, coefficients
    except:
        return 0.0, None

if __name__ == "__main__":
    # Example of fetching data for caching, not used in main() flow
    get_data(ticker="XSD", start_date="2019-01-01", end_date="2025-12-14", api="alpaca")
    #main()
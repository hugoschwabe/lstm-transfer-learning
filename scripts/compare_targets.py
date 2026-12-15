import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from autoresearch import data as data_mod
from autoresearch.strategy import get_high_beta_targets

def calculate_best_hindsight(component_returns: pd.DataFrame, soxl_returns: pd.Series, top_x: int = 5) -> pd.Series:
    """
    Calculates the best hindsight return by picking the top_x performing components
    in the direction of the SOXL return for that interval.
    """
    hindsight = pd.Series(index=component_returns.index, dtype=float)
    
    for idx, row in component_returns.iterrows():
        soxl_ret = soxl_returns.loc[idx]
        
        # Drop NaNs for this specific interval
        valid_returns = row.dropna()
        
        if len(valid_returns) < top_x:
            hindsight.loc[idx] = np.nan
            continue
            
        if soxl_ret > 0:
            # SOXL is up, we want the stocks with the highest positive returns
            top_stocks = valid_returns.nlargest(top_x)
            hindsight.loc[idx] = top_stocks.mean()
        elif soxl_ret < 0:
            # SOXL is down, we want the stocks with the lowest negative returns (most negative)
            bottom_stocks = valid_returns.nsmallest(top_x)
            hindsight.loc[idx] = bottom_stocks.mean()
        else:
            # SOXL is flat
            hindsight.loc[idx] = 0.0
            
    return hindsight

def calculate_directional_quadrants(target: pd.Series, benchmark: pd.Series, name: str):
    """
    Calculates and prints True Positive, True Negative, False Positive, False Negative.
    Positive means > 0, Negative means < 0.
    """
    # Filter out exact zeros to focus on actual directional moves
    mask = (target != 0.0) & (benchmark != 0.0)
    t = target[mask]
    b = benchmark[mask]
    
    total = len(t)
    if total == 0:
        print(f"No non-zero overlapping periods for {name}.")
        return

    true_positive = ((t > 0) & (b > 0)).sum()
    true_negative = ((t < 0) & (b < 0)).sum()
    false_positive = ((t > 0) & (b < 0)).sum()
    false_negative = ((t < 0) & (b > 0)).sum()

    print(f"\n--- Directional Alignment: Risk Parity vs {name} ---")
    print(f"Total Active Periods: {total:,}")
    print(f"True Positive (Both UP):       {true_positive/total*100:6.2f}% ({true_positive:,})")
    print(f"True Negative (Both DOWN):     {true_negative/total*100:6.2f}% ({true_negative:,})")
    print(f"False Positive (RP UP, {name} DOWN):  {false_positive/total*100:6.2f}% ({false_positive:,})")
    print(f"False Negative (RP DOWN, {name} UP):  {false_negative/total*100:6.2f}% ({false_negative:,})")
    print(f"Overall Directional Accuracy:  {(true_positive + true_negative)/total*100:6.2f}%")

def main():
    print("Loading data and calculating comparisons...")
    
    soxl_holdings = [
        "NVDA", "AVGO", "AMD", "QCOM", "TXN", "AMAT", "MU", "INTC", "LRCX", "ADI", 
        "KLAC", "NXPI", "MRVL", "ARM", "ON", "MCHP", "MPWR", "SWKS", "QRVO", "STM", 
        "TER", "WDC", "ENTG", "LSCC", "POWI", "RMBS", "ALGM", "CRUS", "SLAB", "SYNA"
    ]
    
    START_DATE = "2024-04-26"
    END_DATE = "2026-04-26"
    API = "alpaca"
    TARGET_HORIZON = 5
    TOP_X_HINDSIGHT = 3

    # 1. Load exact_y_true and convert from log returns to simple returns
    try:
        df_y = pd.read_csv('results/exact_y_true.csv', index_col=0, parse_dates=True)
    except FileNotFoundError:
        print("Error: results/exact_y_true.csv not found. Run strategy.py first.")
        return
        
    df_y.columns = ['RP_Log_Return']
    # Convert log returns back to simple percentage returns: exp(r/100) - 1
    rp_simple_returns = (np.exp(df_y['RP_Log_Return'] / 100.0) - 1) * 100
    # Make timezone aware
    if rp_simple_returns.index.tz is None:
        rp_simple_returns.index = rp_simple_returns.index.tz_localize('UTC')
    else:
        rp_simple_returns.index = rp_simple_returns.index.tz_convert('UTC')

    # 2. Fetch Data for SOXL and components
    print("Fetching SOXL data...")
    soxl_df = data_mod.get_data("SOXL", START_DATE, END_DATE, API)
    if soxl_df is None or soxl_df.empty:
        print("Could not fetch SOXL data.")
        return
    soxl_closes = soxl_df['close']
    
    print(f"Fetching data for {len(soxl_holdings)} components...")
    component_closes = {}
    for stock in soxl_holdings:
        df = data_mod.get_data(stock, START_DATE, END_DATE, API)
        if df is not None and not df.empty:
            component_closes[stock] = df['close']
            
    component_prices = pd.DataFrame(component_closes).ffill().bfill()
    
    # Align timezones
    if soxl_closes.index.tz is None:
        soxl_closes.index = soxl_closes.index.tz_localize('UTC')
    else:
        soxl_closes.index = soxl_closes.index.tz_convert('UTC')
        
    if component_prices.index.tz is None:
        component_prices.index = component_prices.index.tz_localize('UTC')
    else:
        component_prices.index = component_prices.index.tz_convert('UTC')

    # 3. Calculate 5-minute future simple returns
    print("Calculating 5-minute returns...")
    soxl_future_returns = (soxl_closes.shift(-TARGET_HORIZON) / soxl_closes - 1) * 100
    component_future_returns = (component_prices.shift(-TARGET_HORIZON) / component_prices - 1) * 100
    
    # Align all indices to rp_simple_returns
    common_idx = rp_simple_returns.index.intersection(soxl_future_returns.index).intersection(component_future_returns.index)
    rp_simple_returns = rp_simple_returns.loc[common_idx]
    soxl_future_returns = soxl_future_returns.loc[common_idx]
    component_future_returns = component_future_returns.loc[common_idx]

    # Nullify overnight targets to match exactly how exact_y_true was created
    dates = pd.Series(common_idx.date, index=common_idx)
    target_dates = dates.shift(-TARGET_HORIZON)
    crosses_overnight = dates != target_dates
    
    soxl_future_returns.loc[crosses_overnight] = 0.0
    component_future_returns.loc[crosses_overnight] = 0.0

    # 4. Calculate Best Hindsight
    print(f"Calculating Best Hindsight Target (Top {TOP_X_HINDSIGHT} stocks aligned with SOXL)...")
    hindsight_returns = calculate_best_hindsight(component_future_returns, soxl_future_returns, top_x=TOP_X_HINDSIGHT)

    # Drop NaNs
    valid_mask = rp_simple_returns.notna() & soxl_future_returns.notna() & hindsight_returns.notna()
    rp_simple_returns = rp_simple_returns[valid_mask]
    soxl_future_returns = soxl_future_returns[valid_mask]
    hindsight_returns = hindsight_returns[valid_mask]

    # 5. Magnitude Comparison
    sum_abs_rp = np.abs(rp_simple_returns).sum()
    sum_abs_soxl = np.abs(soxl_future_returns).sum()
    sum_abs_hindsight = np.abs(hindsight_returns).sum()

    print(f'\n--- Absolute Movement (Total PnL Potential) ---')
    print(f'Risk Parity (exact_y_true):  {sum_abs_rp:,.2f}%')
    print(f'SOXL (3x ETF):               {sum_abs_soxl:,.2f}%')
    print(f'Best Hindsight (Top {TOP_X_HINDSIGHT}):     {sum_abs_hindsight:,.2f}%')

    # 6. Directional Quadrant Comparison
    calculate_directional_quadrants(rp_simple_returns, soxl_future_returns, "SOXL")
    calculate_directional_quadrants(rp_simple_returns, hindsight_returns, f"Best Hindsight (Top {TOP_X_HINDSIGHT})")

if __name__ == "__main__":
    main()

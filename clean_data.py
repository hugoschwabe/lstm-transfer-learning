import os
import pandas as pd
from pathlib import Path

def cleanup_and_align_data(data_folder="data"):
    data_dir = Path(data_folder)
    
    # Use rglob to find CSVs in data/ and any subdirectories (like data/beta, data/training)
    csv_files = list(data_dir.rglob("*.csv"))
    if not csv_files:
        print("No CSV files found.")
        return

    # 1. Group files by ticker
    ticker_files = {}
    
    valid_tickers = {
        "SOXL", "QQQ", "NVDA", "AVGO", "AMD", "QCOM", "TXN", "AMAT", "MU", "INTC", "LRCX", "ADI", 
        "KLAC", "NXPI", "MRVL", "ARM", "ON", "MCHP", "MPWR", "SWKS", "QRVO", "STM", 
        "TER", "WDC", "ENTG", "LSCC", "POWI", "RMBS", "ALGM", "CRUS", "SLAB", "SYNA"
    }

    for f in csv_files:
        # Assumes filenames start with the ticker (e.g., NVDA_2026...csv or NVDA_1min.csv)
        ticker = f.name.split('_')[0]
        
        if ticker not in valid_tickers:
            print(f"Deleting invalid ticker file: {f.name}")
            f.unlink()
            continue
            
        if ticker not in ticker_files:
            ticker_files[ticker] = []
        ticker_files[ticker].append(f)
        
    print(f"Found {len(ticker_files)} unique tickers across {len(csv_files)} files.\n")
    
    kept_files = {}

    # 2. Find the file with the latest data point inside the CSV
    for ticker, files in ticker_files.items():
        if len(files) == 1:
            kept_files[ticker] = files[0]
            continue
            
        latest_file = None
        max_timestamp = None
        
        for f in files:
            try:
                # Read only the 'date' column for memory efficiency
                df = pd.read_csv(f, usecols=['date'], parse_dates=['date'])
                if df.empty:
                    continue
                
                file_max = df['date'].max()
                
                if max_timestamp is None or file_max > max_timestamp:
                    max_timestamp = file_max
                    latest_file = f
            except Exception as e:
                print(f"Error reading {f.name}: {e}")
                
        if latest_file:
            kept_files[ticker] = latest_file
            # 3. Delete the redundant files
            for f in files:
                if f != latest_file:
                    print(f"Deleting redundant file for {ticker}: {f.name}")
                    f.unlink()
        else:
            print(f"Warning: No valid data found for {ticker}")

    print("\n--- Deletion phase complete. ---\n")

    if not kept_files:
        return

    # 4. Check if all remaining files have identical timestamps
    print("Verifying if timestamps match exactly across all tickers...")
    
    reference_ticker = list(kept_files.keys())[0]
    reference_file = kept_files[reference_ticker]
    
    try:
        ref_df = pd.read_csv(reference_file, usecols=['date'], parse_dates=['date'])
        reference_timestamps = set(ref_df['date'])
    except Exception as e:
        print(f"Failed to read reference file {reference_file.name}: {e}")
        return

    all_match = True
    mismatched_tickers = []
    
    for ticker, f in kept_files.items():
        if ticker == reference_ticker:
            continue
            
        try:
            df = pd.read_csv(f, usecols=['date'], parse_dates=['date'])
            timestamps = set(df['date'])
            
            if timestamps != reference_timestamps:
                all_match = False
                mismatched_tickers.append(ticker)
                
                missing = len(reference_timestamps - timestamps)
                extra = len(timestamps - reference_timestamps)
                print(f"Mismatch in {ticker} ({f.name}): missing {missing}, extra {extra} compared to {reference_ticker}")
        except Exception as e:
            print(f"Error reading {f.name}: {e}")
            all_match = False

    # 5. Rename files unconditionally since strategy.py handles ffill/bfill
    print("\nRenaming surviving files to {ticker}_1min.csv master format...")
    for ticker, f in kept_files.items():
        new_path = data_dir / f"{ticker}_1min.csv"
        if f != new_path:
            print(f"Renaming {f.name} -> {new_path.name}")
            f.rename(new_path)
    print("\nAll done.")

if __name__ == "__main__":
    cleanup_and_align_data()
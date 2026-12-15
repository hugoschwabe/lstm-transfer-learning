import pandas as pd
from pathlib import Path

def verify_timestamps_aligned(data_folder="data/alpaca"):
    data_dir = Path(data_folder)
    csv_files = list(data_dir.glob("*_1min.csv"))
    
    if not csv_files:
        print("No master CSV files found to verify.")
        return False
        
    reference_file = csv_files[0]
    try:
        ref_df = pd.read_csv(reference_file, usecols=['timestamp'], parse_dates=['timestamp'])
        reference_timestamps = set(ref_df['timestamp'])
    except Exception as e:
        print(f"Failed to read reference file {reference_file.name}: {e}")
        return False

    all_match = True
    for f in csv_files[1:]:
        try:
            df = pd.read_csv(f, usecols=['timestamp'], parse_dates=['timestamp'])
            timestamps = set(df['timestamp'])
            
            if timestamps != reference_timestamps:
                all_match = False
                missing = len(reference_timestamps - timestamps)
                extra = len(timestamps - reference_timestamps)
                print(f"VERIFICATION FAILED: Mismatch in {f.name}: missing {missing}, extra {extra} compared to {reference_file.name}")
        except Exception as e:
            print(f"Error reading {f.name}: {e}")
            all_match = False
            
    if all_match:
        print("VERIFICATION SUCCESS: All files have the exact same timestamps!")
    return all_match

def align_timestamps_across_all_files(data_folder="data"):
    data_dir = Path(data_folder)
    csv_files = list(data_dir.glob("*_1min.csv"))
    
    if not csv_files:
        print("No master CSV files found.")
        return
        
    print(f"Found {len(csv_files)} master files.")
    
    all_timestamps = []
    
    # First pass: find the intersection of all exact timestamps
    for f in csv_files:
        print(f"Reading timestamps from {f.name}...")
        df = pd.read_csv(f, usecols=['timestamp'], parse_dates=['timestamp'])
        all_timestamps.append(set(df['timestamp']))
        
    common_timestamps = set.intersection(*all_timestamps)
    print(f"\nFound {len(common_timestamps)} exact minute timestamps common to ALL files.")
    
    # Second pass: filter and save
    for f in csv_files:
        df = pd.read_csv(f, parse_dates=['timestamp'])
        initial_len = len(df)
        
        filtered_df = df[df['timestamp'].isin(common_timestamps)].copy()
        
        filtered_df.sort_values('timestamp', inplace=True)
        filtered_df.set_index('timestamp', inplace=True)
        
        filtered_df.to_csv(f)
        
        final_len = len(filtered_df)
        print(f"{f.name}: {initial_len} -> {final_len} rows (dropped {initial_len - final_len})")
        
    print("\n--- Running Verification ---")
    verify_timestamps_aligned(data_folder)

def reindex_existing_csvs(data_folder="data/alpaca"):
    print("Reindexing existing CSVs to strict 09:30-15:59 grid...")
    data_dir = Path(data_folder)
    csv_files = list(data_dir.glob("*_1min.csv"))
    
    for f in csv_files:
        df = pd.read_csv(f, parse_dates=['timestamp'], index_col='timestamp')
        initial_len = len(df)
        
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize('UTC')
            
        df = df.tz_convert('US/Eastern')
        df = df.between_time('09:30', '15:59')
        
        def resample_day(group):
            if group.empty: return group
            current_date = group.index[0].date()
            start_time = pd.Timestamp(current_date).replace(hour=9, minute=30).tz_localize('US/Eastern')
            end_time = pd.Timestamp(current_date).replace(hour=15, minute=59).tz_localize('US/Eastern')
            target_index = pd.date_range(start=start_time, end=end_time, freq='1min')
            
            resampled = group.reindex(target_index)
            resampled.index.name = 'timestamp'
            
            if 'close' in resampled.columns:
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
            
        df = df.groupby(df.index.date).apply(resample_day)
        
        if isinstance(df.index, pd.MultiIndex):
            df.reset_index(level=0, drop=True, inplace=True)
            
        df = df.tz_convert('UTC')
        df = df[~df.index.duplicated(keep='last')]
        df.sort_index(inplace=True)
        
        df.to_csv(f)
        print(f"{f.name}: {initial_len} -> {len(df)} rows")
    
    print("\n--- Running Verification ---")
    verify_timestamps_aligned(data_folder)

if __name__ == "__main__":
    #reindex_existing_csvs()
    #align_timestamps_across_all_files()
    verify_timestamps_aligned()
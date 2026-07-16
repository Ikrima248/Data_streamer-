import pandas as pd
import numpy as np
from time_converter import TimeStandardizer
from backtest_engine import DataAligner, Portfolio, PointInTimeEnvironment

def run_tests():
    print("🚀 Starting Backtest Engine & Data Versioning Verification Suite...")
    
    # ==========================================
    # 1. SETUP ASYNCHRONOUS TEST DATA
    # ==========================================
    # Tickers AAPL and MSFT trading at different EST/GMT times
    price_data = {
        'timestamp': [
            '2026-07-16 09:30:00', # AAPL EST
            '2026-07-16 09:30:00', # MSFT EST
            '2026-07-16 10:00:00', # AAPL EST
            '2026-07-16 10:30:00', # MSFT EST
            '2026-07-16 16:00:00', # AAPL EST
            '2026-07-16 16:00:00', # MSFT EST
        ],
        'ticker': ['AAPL', 'MSFT', 'AAPL', 'MSFT', 'AAPL', 'MSFT'],
        'close': [150.0, 250.0, 151.0, 252.0, 152.5, 255.0]
    }
    price_df = pd.DataFrame(price_data)
    
    # Asynchronous Macro/Sentiment Feature (recorded in Indian Standard Time (IST) = GMT + 5.5)
    # Releases:
    # 1. IST 14:00 (GMT 08:30) -> sentiment = 0.5 (Before market opens)
    # 2. IST 16:00 (GMT 10:30) -> sentiment = 0.8 (During market)
    # 3. IST 22:00 (GMT 16:30) -> sentiment = -0.2 (Post-market close)
    feature_data = {
        'release_time': [
            '2026-07-16 14:00:00', 
            '2026-07-16 16:00:00', 
            '2026-07-16 22:00:00'
        ],
        'sentiment': [0.5, 0.8, -0.2]
    }
    feature_df = pd.DataFrame(feature_data)
    
    print("\n[Step 1] Standardizing timestamps to GMT...")
    # Convert prices (EST = GMT - 5)
    price_gmt = TimeStandardizer.to_gmt(price_df, time_col='timestamp', source_tz_code='EST', target_col='gmt_time')
    # Convert macro features (IST = GMT + 5.5)
    feature_gmt = TimeStandardizer.to_gmt(feature_df, time_col='release_time', source_tz_code='IST', target_col='gmt_time')
    
    print("\n--- Standardized Prices ---")
    print(price_gmt)
    print("\n--- Standardized Features ---")
    print(feature_gmt)
    
    # ==========================================
    # 2. DATA ALIGNMENT TESTS (merge_asof backward)
    # ==========================================
    print("\n[Step 2] Performing backward Data Alignment...")
    aligned_df = DataAligner.align(
        datasets=[price_gmt, feature_gmt],
        on_col='gmt_time'
    )
    print("\n--- Aligned Master DataFrame ---")
    print(aligned_df)
    
    # Assertions on alignment to confirm no look-ahead:
    # At 14:30 GMT (first market prices), the most recent feature release is at 10:30 GMT (sentiment 0.8).
    # The sentiment released at 16:30 GMT (-0.2) is in the future relative to 14:30 GMT and must NOT be visible.
    first_step_sentiment = aligned_df.loc[aligned_df['gmt_time'] == pd.Timestamp('2026-07-16 14:30:00', tz='UTC'), 'sentiment'].values[0]
    assert first_step_sentiment == 0.8, f"Look-ahead or alignment error! Expected sentiment 0.8, got {first_step_sentiment}"
    
    # At 21:00 GMT, the sentiment release at 16:30 GMT (-0.2) is now in the past and must be visible.
    final_step_sentiment = aligned_df.loc[aligned_df['gmt_time'] == pd.Timestamp('2026-07-16 21:00:00', tz='UTC'), 'sentiment'].values[0]
    assert final_step_sentiment == -0.2, f"Look-ahead or alignment error! Expected sentiment -0.2, got {final_step_sentiment}"
    
    print("✅ Data Aligner tests passed. Alignment conforms to strict backward-only lookback.")
    
    # ==========================================
    # 3. ENVIRONMENT & SIMULATION LOOP
    # ==========================================
    print("\n[Step 3] Initializing Point-in-Time Simulation Environment...")
    env = PointInTimeEnvironment(aligned_df, time_col='gmt_time')
    portfolio = Portfolio(initial_cash=100000.0)
    
    # A simple strategy logic:
    # If sentiment > 0.6, buy 100 shares of AAPL if we don't own it.
    # If sentiment <= 0.0, sell all positions.
    current_time = env.reset()
    has_more_ticks = True
    
    print("\n--- Running Simulation Loop ---")
    step_num = 1
    while has_more_ticks:
        # 1. Get current prices for mark_to_market
        prices = env.get_current_prices()
        
        # 2. MARK TO MARKET (valuation) before new trades
        nav = portfolio.mark_to_market(current_time, prices)
        
        # 3. GET Isolated PiT Data Slice (to evaluate features dynamically)
        pit_slice = env.get_pit_slice()
        
        # Fetch current sentiment from pit_slice (validating isolation)
        current_sentiment = pit_slice.loc[pit_slice['gmt_time'] == current_time, 'sentiment'].values[-1]
        
        print(f"Step {step_num} | Time: {current_time} | NAV: ${nav:,.2f} | Current Sentiment: {current_sentiment}")
        
        # 4. STRATEGY LOGIC & EXECUTION
        aapl_price = prices.get('AAPL', np.nan)
        if current_sentiment > 0.6 and not pd.isna(aapl_price):
            if portfolio.get_position('AAPL') == 0:
                print(f"  👉 SIGNAL: Sentiment ({current_sentiment}) > 0.6. Buying 100 AAPL at ${aapl_price}")
                portfolio.execute_trade(current_time, 'AAPL', 100, aapl_price)
        elif current_sentiment <= 0.0 and not pd.isna(aapl_price):
            aapl_position = portfolio.get_position('AAPL')
            if aapl_position > 0:
                print(f"  👉 SIGNAL: Sentiment ({current_sentiment}) <= 0.0. Selling all AAPL at ${aapl_price}")
                portfolio.execute_trade(current_time, 'AAPL', -aapl_position, aapl_price)
                
        has_more_ticks = env.step()
        if has_more_ticks:
            current_time = env.get_current_time()
            step_num += 1
            
    print("\n✅ Simulation completed successfully.")
    
    # ==========================================
    # 4. ZERO-COPY VERSION VERIFICATION
    # ==========================================
    print("\n[Step 4] Verifying Zero-Copy Reference Versioning...")
    # Retrieve a specific historical version
    # Let's request the version at the first step: 2026-07-16 14:30:00+00:00
    first_ts = env.clock[0]
    v_hash = env.step_versions[first_ts]
    
    print(f"Requesting version key '{v_hash}' corresponding to cutoff timestamp {first_ts}...")
    version_slice = env.version_manager.get_version(v_hash)
    
    print("--- Retrieved Version Slice ---")
    print(version_slice)
    
    # Verify that the retrieved slice does not contain any future timestamps
    max_time_in_slice = version_slice['gmt_time'].max()
    assert max_time_in_slice <= first_ts, f"Look-ahead violation in version slice! Max time found: {max_time_in_slice}"
    assert len(version_slice) == 2, f"Expected 2 rows in first slice (AAPL and MSFT at 14:30 GMT), got {len(version_slice)}"
    
    print("✅ Zero-Copy Reference Versioning verification passed.")
    print("\n🎉 ALL TESTS PASSED SUCCESSFULLY! The backtesting framework is correct and robust.")

if __name__ == "__main__":
    run_tests()

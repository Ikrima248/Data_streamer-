# Point-in-Time (PiT) Event-Driven Backtesting Framework

A professional-grade quantitative backtesting framework in Python designed to eliminate look-ahead bias and timezone synchronization errors in asynchronous historical datasets.

---

## 🚀 Key Features

*   **Strict Point-in-Time (PiT) Isolation**: The simulation clock enforces that any feature calculation or strategy decision at step $T$ only accesses data where $t \le T$.
*   **Order of Operations (Mark-to-Market First)**: Ensures existing positions are valued using the latest prices *before* any strategy signals trigger execution, reflecting realistic portfolio valuation.
*   **Time Standardization**: Sanitizes and converts naive multi-timezone inputs into a standardized GMT (UTC) clock using a predefined hashmap of timezone offsets (avoiding unstable IANA lookup guessing).
*   **Data Aligner (Union GMT Timeline)**: Creates a Master Clock from the sorted union of all unique timestamps across different files. It aligns asynchronous price feeds (high frequency) and macro variables (low frequency) using backward-looking merges (`pd.merge_asof`).
*   **Multi-Ticker Rectangularization**: Expands the Master Clock grid across all tickers to prevent data dropping while automatically broadcasting macro features to all tickers at each clock tick.
*   **Zero-Copy Pointer Versioning**: Maps unique version hashes to cutoff timestamps in $O(1)$ extra space, allowing dynamic on-the-fly reconstruction of the state of the universe at any historical step.

---

## 📂 Codebase Structure

```
├── backtest_engine.py   # Core classes: DataAligner, Portfolio, PointInTimeEnvironment, DataVersioningManager
├── time_converter.py    # Standardizes times into GMT using TimeStandardizer offset mapping
├── test_suite.py        # Comprehensive verification test script with asynchronous simulated data
├── testing.ipynb        # Jupyter notebook demonstrating time standardization
└── .gitignore           # Ignores __pycache__ and system metadata files
```

---

## 🛠️ Installation & Setup

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/Ikrima248/Data_streamer-.git
    cd "Data streaming "
    ```

2.  **Dependencies**:
    Ensure you have `pandas` and `numpy` installed:
    ```bash
    pip install pandas numpy
    ```

---

## 🔬 Running the Verification Tests

A validation script is included to test multi-ticker alignment, timezone conversions, mark-to-market valuations, and zero-copy pointer versioning:

```bash
python3 test_suite.py
```

### Expected Output
```text
🚀 Starting Backtest Engine & Data Versioning Verification Suite...

[Step 1] Standardizing timestamps to GMT...
--- Standardized Prices ---
...
--- Standardized Features ---
...

[Step 2] Performing backward Data Alignment...
--- Aligned Master DataFrame ---
                    gmt_time ticker  close  sentiment
0  2026-07-16 08:30:00+00:00   AAPL    NaN        0.5
1  2026-07-16 08:30:00+00:00   MSFT    NaN        0.5
2  2026-07-16 10:30:00+00:00   AAPL    NaN        0.8
...
12 2026-07-16 21:00:00+00:00   AAPL  152.5       -0.2
13 2026-07-16 21:00:00+00:00   MSFT  255.0       -0.2
✅ Data Aligner tests passed. Alignment conforms to strict backward-only lookback.

[Step 3] Initializing Point-in-Time Simulation Environment...
--- Running Simulation Loop ---
Step 1 | Time: 2026-07-16 08:30:00+00:00 | NAV: $100,000.00 | Current Sentiment: 0.5
Step 2 | Time: 2026-07-16 10:30:00+00:00 | NAV: $100,000.00 | Current Sentiment: 0.8
Step 3 | Time: 2026-07-16 14:30:00+00:00 | NAV: $100,000.00 | Current Sentiment: 0.8
  👉 SIGNAL: Sentiment (0.8) > 0.6. Buying 100 AAPL at $150.0
...
Step 6 | Time: 2026-07-16 16:30:00+00:00 | NAV: $100,100.00 | Current Sentiment: -0.2
  👉 SIGNAL: Sentiment (-0.2) <= 0.0. Selling all AAPL at $151.0
Step 7 | Time: 2026-07-16 21:00:00+00:00 | NAV: $100,100.00 | Current Sentiment: -0.2
✅ Simulation completed successfully.

[Step 4] Verifying Zero-Copy Reference Versioning...
Requesting version key '3b24b6c9168b' corresponding to cutoff timestamp 2026-07-16 08:30:00+00:00...
--- Retrieved Version Slice ---
                   gmt_time ticker  close  sentiment
0 2026-07-16 08:30:00+00:00   AAPL    NaN        0.5
1 2026-07-16 08:30:00+00:00   MSFT    NaN        0.5
✅ Zero-Copy Reference Versioning verification passed.

🎉 ALL TESTS PASSED SUCCESSFULLY! The backtesting framework is correct and robust.
```

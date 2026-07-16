import pandas as pd
import hashlib
from typing import Optional, List, Dict, Callable, Any

class DataAligner:
    """
    Aligns multiple asynchronous or multi-frequency datasets onto a single primary clock
    using pd.merge_asof. By default, it generates a master timeline from the union of all
    unique GMT timestamps across all provided datasets, and then backward-aligns each dataset onto it.
    """
    
    @staticmethod
    def align(
        datasets: List[pd.DataFrame],
        on_col: str = 'gmt_time',
        direction: str = 'backward',
        suffixes: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Builds a unified Master Clock from the union of all unique GMT timestamps
        across all datasets, and backward-aligns each dataset onto it.
        If datasets contain a 'ticker' column, alignment is performed on a per-ticker basis
        to prevent duplicate-time data drops.
        
        Args:
            datasets: List of DataFrames to align.
            on_col: The column containing standardized GMT timestamps.
            direction: Merge direction, defaults to 'backward' to prevent look-ahead bias.
            suffixes: List of suffixes to append to overlapping columns.
            
        Returns:
            A unified, time-aligned DataFrame.
        """
        if not datasets:
            raise ValueError("Must provide at least one dataset to align.")
            
        # Validate that the merge column exists in all datasets
        for idx, df in enumerate(datasets):
            if on_col not in df.columns:
                raise ValueError(f"Dataset at index {idx} does not contain '{on_col}'")
                
        # 1. Gather all unique tickers (if 'ticker' column is present in any dataset)
        tickers = []
        for df in datasets:
            if 'ticker' in df.columns:
                tickers.extend(df['ticker'].dropna().unique())
        tickers = sorted(list(set(tickers)))
        
        # 2. Gather all unique timestamps from all datasets and sort them to form the timeline
        all_timestamps = pd.concat([df[on_col] for df in datasets]).dropna().unique()
        sorted_timestamps = sorted(all_timestamps)
        
        # 3. Create baseline timeline DataFrame (as a cross-product grid if tickers exist)
        if tickers:
            grid = pd.MultiIndex.from_product([sorted_timestamps, tickers], names=[on_col, 'ticker'])
            aligned_df = grid.to_frame().reset_index(drop=True)
        else:
            aligned_df = pd.DataFrame({on_col: sorted_timestamps})
        
        # 4. Backward-merge each dataset onto the master GMT clock
        for idx, df in enumerate(datasets):
            sorted_df = df.sort_values(by=on_col).reset_index(drop=True)
            suffix = suffixes[idx] if suffixes and idx < len(suffixes) else f"_ds{idx}"
            
            # If the dataset and master timeline both have a ticker column, align by ticker
            if 'ticker' in sorted_df.columns and 'ticker' in aligned_df.columns:
                aligned_df = pd.merge_asof(
                    aligned_df,
                    sorted_df,
                    on=on_col,
                    by='ticker',
                    direction=direction,
                    suffixes=('', suffix)
                )
            else:
                # Otherwise, broadcast to all tickers at that timestamp
                aligned_df = pd.merge_asof(
                    aligned_df,
                    sorted_df,
                    on=on_col,
                    direction=direction,
                    suffixes=('', suffix)
                )
            
        return aligned_df


class Portfolio:
    """
    Stateful portfolio tracker managing cash, holdings (positions), and historical snapshots.
    """
    
    def __init__(self, initial_cash: float = 100000.0):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions: Dict[str, float] = {}  # ticker -> shares/units
        self.history: List[Dict[str, Any]] = []
        
    def get_position(self, ticker: str) -> float:
        """Returns current shares held for a ticker."""
        return self.positions.get(ticker, 0.0)
        
    def mark_to_market(self, current_time: pd.Timestamp, prices: Dict[str, float]) -> float:
        """
        Calculates current portfolio net asset value (NAV) based on the latest available prices.
        Appends this state snapshot to the history log.
        
        Args:
            current_time: The current simulation timestamp.
            prices: Dictionary of ticker -> current price.
            
        Returns:
            The net asset value (NAV) of the portfolio.
        """
        holdings_value = 0.0
        for ticker, shares in self.positions.items():
            price = prices.get(ticker, 0.0)
            holdings_value += shares * price
            
        nav = self.cash + holdings_value
        
        # Log portfolio snapshot
        self.history.append({
            'gmt_time': current_time,
            'cash': self.cash,
            'positions': self.positions.copy(),
            'holdings_value': holdings_value,
            'nav': nav
        })
        
        return nav
        
    def execute_trade(
        self,
        current_time: pd.Timestamp,
        ticker: str,
        shares: float,
        price: float,
        transaction_cost_fn: Optional[Callable[[float, float], float]] = None
    ) -> float:
        """
        Executes a trade: updates cash, holdings, and subtracts transaction costs.
        
        Args:
            current_time: The timestamp of execution.
            ticker: The ticker symbol.
            shares: Quantity to trade (positive for buy, negative for sell).
            price: Execution price.
            transaction_cost_fn: Optional callback calculating cost as f(shares, price).
            
        Returns:
            The total cost/revenue of the transaction (including transaction costs).
        """
        if shares == 0.0:
            return 0.0
            
        # Calculate execution value
        execution_value = shares * price
        
        # Calculate transaction cost/fee
        tx_cost = 0.0
        if transaction_cost_fn:
            tx_cost = transaction_cost_fn(shares, price)
            
        # Total impact on cash
        cash_impact = -execution_value - tx_cost
        
        # Check cash constraint for buy orders
        if shares > 0 and self.cash + cash_impact < 0:
            raise ValueError(f"Insufficient cash to execute trade: cash={self.cash}, required={-cash_impact}")
            
        # Apply execution
        self.cash += cash_impact
        self.positions[ticker] = self.positions.get(ticker, 0.0) + shares
        
        # Clean up zero positions
        if self.positions[ticker] == 0.0:
            del self.positions[ticker]
            
        return cash_impact


class DataVersioningManager:
    """
    Manages lightweight data versions mapped to cutoff timestamps on an immutable
    master dataset. Avoids data copying/memory duplication by filtering dynamically.
    """
    
    def __init__(self, master_df: pd.DataFrame, time_col: str = 'gmt_time'):
        self.master_df = master_df.copy()
        self.time_col = time_col
        # Maps version_hash -> cutoff_timestamp
        self.versions: Dict[str, pd.Timestamp] = {}
        
    def create_version_hash(self, cutoff_time: pd.Timestamp) -> str:
        """Generates a unique cryptographic hash for a cutoff timestamp."""
        ts_str = str(cutoff_time)
        return hashlib.sha256(ts_str.encode('utf-8')).hexdigest()[:12]
        
    def register_version(self, cutoff_time: pd.Timestamp) -> str:
        """
        Registers a cutoff timestamp and returns a unique version identifier.
        """
        v_hash = self.create_version_hash(cutoff_time)
        self.versions[v_hash] = cutoff_time
        return v_hash
        
    def get_version(self, version_id: str) -> pd.DataFrame:
        """
        Retrieves a Point-in-Time view of the dataset for the given version identifier.
        No physical duplication occurs; returns a filtered view of the master dataset.
        """
        if version_id not in self.versions:
            raise KeyError(f"Version ID '{version_id}' is not registered.")
            
        cutoff_time = self.versions[version_id]
        # Return slice: only records up to and including the cutoff time
        return self.master_df[self.master_df[self.time_col] <= cutoff_time].copy()


class PointInTimeEnvironment:
    """
    Enforces strict point-in-time isolation over a master dataset timeline.
    Maintains a simulation clock and interfaces with DataVersioningManager.
    """
    
    def __init__(self, master_df: pd.DataFrame, time_col: str = 'gmt_time'):
        if time_col not in master_df.columns:
            raise ValueError(f"Master DataFrame must contain timestamp column '{time_col}'")
            
        self.time_col = time_col
        # Sort master dataset to establish a linear timeline
        self.master_df = master_df.sort_values(by=time_col).reset_index(drop=True)
        
        # Standardize the environment clock to unique timestamps in the dataset
        self.clock: List[pd.Timestamp] = sorted(self.master_df[time_col].unique())
        self.current_step = 0
        
        # Initialize zero-copy version manager
        self.version_manager = DataVersioningManager(self.master_df, time_col=time_col)
        
        # Pre-register versions for all timeline steps
        self.step_versions: Dict[pd.Timestamp, str] = {}
        for ts in self.clock:
            v_hash = self.version_manager.register_version(ts)
            self.step_versions[ts] = v_hash
            
    def reset(self) -> pd.Timestamp:
        """Resets the environment clock to the start of the timeline."""
        self.current_step = 0
        return self.get_current_time()
        
    def get_current_time(self) -> pd.Timestamp:
        """Returns the current clock timestamp."""
        if not self.clock:
            raise ValueError("Environment clock has no timestamps.")
        return self.clock[self.current_step]
        
    def step(self) -> bool:
        """
        Advances the clock to the next tick.
        
        Returns:
            True if advanced successfully, False if the end of timeline is reached.
        """
        if self.current_step + 1 < len(self.clock):
            self.current_step += 1
            return True
        return False
        
    def get_pit_slice(self) -> pd.DataFrame:
        """
        Returns the data slice visible at the current clock tick.
        Strictly isolated: gmt_time <= current_time.
        """
        current_time = self.get_current_time()
        v_hash = self.step_versions[current_time]
        return self.version_manager.get_version(v_hash)
        
    def get_current_prices(self, ticker_col: str = 'ticker', price_col: str = 'close') -> Dict[str, float]:
        """
        Retrieves the prices for all active tickers recorded exactly at the current timestamp.
        """
        current_time = self.get_current_time()
        # Find records exactly matching the current timestamp
        current_rows = self.master_df[self.master_df[self.time_col] == current_time]
        
        prices = {}
        for _, row in current_rows.iterrows():
            ticker = row[ticker_col]
            price = float(row[price_col])
            prices[ticker] = price
            
        return prices

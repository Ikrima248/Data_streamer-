import pandas as pd
import numpy as np
from typing import Optional

class TimeStandardizer:
    """
    A utility class dedicated to sanitizing, parsing, and standardizing 
    various datetime formats and timezones into a unified GMT (UTC) clock.
    """
    
    # Hashmap mapping user-provided timezone codes to their hour offset from GMT.
    # Local Time = GMT + Offset
    TIMEZONE_OFFSETS = {
        # --- UTC / GMT ---
        'GMT': 0.0, 'UTC': 0.0, 'Z': 0.0,
        
        # --- North & South America ---
        'HST': -10.0,               # Hawaii Standard Time
        'AKST': -9.0, 'AKDT': -8.0, # Alaska Time
        'PST': -8.0,  'PDT': -7.0,  # Pacific Time (US)
        'MST': -7.0,  'MDT': -6.0,  # Mountain Time (US)
        'CST': -6.0,  'CDT': -5.0,  # Central Time (US)
        'EST': -5.0,  'EDT': -4.0,  # Eastern Time (US)
        'AST': -4.0,  'ADT': -3.0,  # Atlantic Time
        'NST': -3.5,  'NDT': -2.5,  # Newfoundland Time
        'BRT': -3.0,  'BRST': -2.0, # Brasilia Time
        
        # --- Europe & Africa ---
        'WET': 0.0,   'WEST': 1.0,  # Western European Time
        'BST': 1.0,                 # British Summer Time
        'CET': 1.0,   'CEST': 2.0,  # Central European Time
        'EET': 2.0,   'EEST': 3.0,  # Eastern European Time
        'MSK': 3.0,                 # Moscow Time
        'WAT': 1.0,                 # West Africa Time
        'CAT': 2.0,                 # Central Africa Time
        'SAST': 2.0,                # South African Standard Time
        'EAT': 3.0,                 # East Africa Time
        
        # --- Asia & Middle East ---
        'TRT': 3.0,                 # Turkey Time
        'AST_ME': 3.0,              # Arabia Standard Time (Using _ME to avoid Atlantic clash)
        'GST': 4.0,                 # Gulf Standard Time (Dubai)
        'PKT': 5.0,                 # Pakistan Standard Time
        'IST': 5.5,                 # India Standard Time
        'NPT': 5.75,                # Nepal Time
        'BDT': 6.0,                 # Bangladesh Time
        'ICT': 7.0,                 # Indochina Time
        'WIB': 7.0,                 # Western Indonesian Time
        'SGT': 8.0,                 # Singapore Time
        'HKT': 8.0,                 # Hong Kong Time
        'CCT': 8.0,                 # China Coast Time (Beijing)
        'WITA': 8.0,                # Central Indonesian Time
        'JST': 9.0,                 # Japan Standard Time
        'KST': 9.0,                 # Korea Standard Time
        'WIT': 9.0,                 # Eastern Indonesian Time
        
        # --- Australia & Pacific ---
        'AWST': 8.0,                # Australian Western Standard
        'ACWST': 8.75,              # Australian Central Western
        'ACST': 9.5,  'ACDT': 10.5, # Australian Central Standard/Daylight
        'AEST': 10.0, 'AEDT': 11.0, # Australian Eastern Standard/Daylight
        'FJT': 12.0,                # Fiji Time
        'NZST': 12.0, 'NZDT': 13.0, # New Zealand Time
    }
    
    @staticmethod
    def to_gmt(
        df: pd.DataFrame, 
        time_col: str, 
        source_tz_code: Optional[str] = None, 
        target_col: str = 'date'
    ) -> pd.DataFrame:
        """
        Converts a specified time column in a DataFrame to timezone-aware GMT (UTC)
        using a user-provided timezone code and a predefined hashmap of offsets.
        """
        if time_col not in df.columns:
            raise ValueError(f"Column '{time_col}' not found in DataFrame.")
            
        # Create a copy to avoid mutating the original dataframe
        processed_df = df.copy()
        
        try:
            parsed_time = pd.to_datetime(processed_df[time_col], errors='coerce')
        except Exception:
            parsed_time = pd.to_datetime(processed_df[time_col], unit='s', errors='coerce')
            
        invalid_times = parsed_time.isna().sum()
        if invalid_times > 0:
            print(f"Warning: Dropped {invalid_times} rows due to unparseable timestamps.")
            processed_df = processed_df[parsed_time.notna()]
            parsed_time = parsed_time.dropna()

        # 2. Handle Timezones using the Hashmap
        if parsed_time.dt.tz is None:
            if source_tz_code:
                code_upper = source_tz_code.upper().strip()
                if code_upper in TimeStandardizer.TIMEZONE_OFFSETS:
                    offset_hours = TimeStandardizer.TIMEZONE_OFFSETS[code_upper]
                    
                    # Local Time = GMT + Offset  =>  GMT = Local Time - Offset
                    # We subtract the offset to shift the naive local time back to GMT
                    parsed_time = parsed_time - pd.Timedelta(hours=offset_hours)
                    
                    # Now that the numbers reflect GMT, we officially attach the UTC timezone tag
                    parsed_time = parsed_time.dt.tz_localize('UTC')
                else:
                    print(f"⚠️ WARNING: Timezone code '{source_tz_code}' not found in hashmap. Assuming data is already GMT.")
                    parsed_time = parsed_time.dt.tz_localize('UTC')
            else:
                print(f"⚠️ WARNING: No source_tz_code provided for naive datetimes in '{time_col}'. Assuming data is already GMT.")
                parsed_time = parsed_time.dt.tz_localize('UTC')
        else:
            # If it already has a timezone (e.g., ISO 8601 strings with offsets like '+05:30'),
            # simply convert it to GMT/UTC.
            parsed_time = parsed_time.dt.tz_convert('UTC')
            
        # 3. Assign the standardized time to the target column
        processed_df[target_col] = parsed_time
        
        if target_col != time_col:
            processed_df = processed_df.drop(columns=[time_col])
            
        # 4. CRITICAL: Always sort by time. 
        processed_df = processed_df.sort_values(by=target_col).reset_index(drop=True)
        
        return processed_df
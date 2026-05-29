def create_target_features(df):
    """
    Engineers the target variable by creating categorical finish groups.
    
    Args:
        df (pd.DataFrame): The input DataFrame, must contain 'status' and 'positionOrder'.
        
    Returns:
        pd.DataFrame: The DataFrame with 'target' and 'encoded_targets' columns added.
    """
    def target_finish(row):
        finished = row['status'] == 'Finished' or row['status'].startswith('+')
        if not finished:
            return 'DNF'
        
        result = row['positionOrder']
        if result <= 3:
           return 'Podium'
        elif result <= 10:
           return 'Points Finish'
        elif result <= 15:
           return 'Midfield Finish'
        else:
           return 'Backmarker Finish'

    df['target'] = df.apply(target_finish, axis=1)

    target_mapping = {
        'Podium': 0, 
        'Points Finish': 1,
        'Midfield Finish': 2,
        'Backmarker Finish': 3, 
        'DNF': 4
    }
    df['encoded_targets'] = df['target'].map(target_mapping)
    
    return df

def create_rolling_features(df):
    df = df.sort_values(['driverId', 'date']).reset_index(drop=True)

    df['rolling_avg_finish_3'] = (
        df.groupby('driverId')['positionOrder']
        .apply(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .reset_index(level=0, drop=True)
    )
    df['driver_track_avg_finish'] = (
        df.groupby(['driverId', 'race_name'])['positionOrder']
        .apply(lambda s: s.shift(1).expanding().mean())
        .reset_index(level=[0, 1], drop=True)
    )
    df['grid_historical_avg_finish'] = (
        df.groupby('grid')['positionOrder']
        .apply(lambda s: s.shift(1).expanding().mean())
        .reset_index(level=0, drop=True)
    )
    df['season_points_prev'] = (
        df.groupby([df['year'], 'driverId'])['driver_standing_points']
        .shift(1)
        .fillna(0)
    )

    mean_finish = df['positionOrder'].mean()
    df['rolling_avg_finish_3'] = df['rolling_avg_finish_3'].fillna(mean_finish)
    df['driver_track_avg_finish'] = df['driver_track_avg_finish'].fillna(mean_finish)
    df['grid_historical_avg_finish'] = df['grid_historical_avg_finish'].fillna(mean_finish)

    return df


def get_driver_experience(df):
    # using years first, as exact races completed could lead to data leakage and is also more complex to calculate
    """
    Engineers a 'driver_experience' feature.
    
    Args:
        df (pd.DataFrame): The input DataFrame, must contain 'driverId' and 'year'.
        
    Returns:
        pd.DataFrame: The DataFrame with 'driver_experience' column added.
    """
    # Calculate the first year each driver participated
    first_year = df.groupby('driverId')['year'].min().reset_index()
    first_year = first_year.rename(columns={'year': 'first_year'})
    
    # Merge this back into the main dataframe
    df = df.merge(first_year, on='driverId', how='left')
    
    # Calculate experience in years
    df['driver_experience'] = df['year'] - df['first_year']
    
    return df

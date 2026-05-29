import pandas as pd

def load_and_merge_data(base_path='data/processed/'):
    """
    Loads all processed CSV files from the 'data/processed' directory 
    and merges them into a single DataFrame.
    """
    try:
        races = pd.read_csv(f'{base_path}races.csv')
        results = pd.read_csv(f'{base_path}results.csv')
        qualifying = pd.read_csv(f'{base_path}qualifying.csv')
        driver_standings = pd.read_csv(f'{base_path}driver_standings.csv')
        constructor_standings = pd.read_csv(f'{base_path}constructor_standings.csv')
        drivers = pd.read_csv(f'{base_path}drivers.csv')
        constructors = pd.read_csv(f'{base_path}constructors.csv')
        status = pd.read_csv(f'{base_path}status.csv')
        pit_stops = pd.read_csv(f'{base_path}pit_stops.csv')
    except FileNotFoundError as e:
        print(f"Error loading data files. Make sure you are running this from the project root directory.")
        print(f"Missing file: {e.filename}")
        return None

    # --- Feature Engineering on Pit Stops ---
    # Count the number of pit stops for each driver in each race
    pit_stop_count = pit_stops.groupby(['raceId', 'driverId'])['stop'].count().reset_index()
    pit_stop_count = pit_stop_count.rename(columns={'stop': 'pit_stop_count'})

    # Rename columns to avoid conflicts during merge
    races = races.rename(columns={'name': 'race_name'})
    qualifying = qualifying.rename(columns={'position': 'qualifying_position'})
    driver_standings = driver_standings.rename(columns={
        'position': 'driver_standing_position',
        'points': 'driver_standing_points',
        'wins': 'driver_standing_wins'
    })
    constructor_standings = constructor_standings.rename(columns={
        'position': 'constructor_standing_position',
        'points': 'constructor_standing_points',
        'win': 'constructor_standing_wins'
    })
    drivers = drivers.rename(columns={
        'forename': 'driver_first_name',
        'surname': 'driver_last_name',
        'nationality': 'driver_nationality'
    })
    constructors = constructors.rename(columns={
        'name': 'constructor_name',
        'nationality': 'constructor_nationality'
    })

    # Merge all dataframes into one
    merged_dataset = (results
                      .merge(races, on='raceId')
                      .merge(drivers, on='driverId')
                      .merge(constructors, on='constructorId')
                      .merge(status, on='statusId')
                      .merge(qualifying, on=['raceId', 'driverId'], how='left')
                      .merge(driver_standings, on=['raceId', 'driverId'], how='left')
                      .merge(constructor_standings, on=['raceId', 'constructorId'], how='left')
                      .merge(pit_stop_count, on=['raceId', 'driverId'], how='left')
    )
    
    # Impute missing values
    merged_dataset['qualifying_position'] = merged_dataset['qualifying_position'].fillna(20)
    merged_dataset['pit_stop_count'] = merged_dataset['pit_stop_count'].fillna(0)

    return merged_dataset

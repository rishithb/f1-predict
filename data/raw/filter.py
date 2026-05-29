import pandas as pd
import os

# Set path to where the CSVs are
path = '/Users/rishithbandi/Important/ML-FINAL/data/raw/'

# Load
races        = pd.read_csv(path + 'races.csv')
results      = pd.read_csv(path + 'results.csv')
qualifying   = pd.read_csv(path + 'qualifying.csv')
driver_standings  = pd.read_csv(path + 'driver_standings.csv')
constructor_standings  = pd.read_csv(path + 'constructor_standings.csv')
pit_stops    = pd.read_csv(path + 'pit_stops.csv')
drivers      = pd.read_csv(path + 'drivers.csv')
constructors = pd.read_csv(path + 'constructors.csv')
status       = pd.read_csv(path + 'status.csv')

# Create output directory
output_path = '/Users/rishithbandi/Important/ML-FINAL/data/processed/'
os.makedirs(output_path, exist_ok=True)

# filter csv files to keep data from 2014-2024 only
races = races[races['year'] >= 2014]
race_ids = races['raceId'].unique()

results     = results[results['raceId'].isin(race_ids)]
qualifying  = qualifying[qualifying['raceId'].isin(race_ids)]
driver_standings = driver_standings[driver_standings['raceId'].isin(race_ids)]
constructor_standings = constructor_standings[constructor_standings['raceId'].isin(race_ids)]
pit_stops   = pit_stops[pit_stops['raceId'].isin(race_ids)]

races        = races[['raceId','year','round','circuitId','date','name']]
results      = results[['resultId','raceId','driverId','constructorId','grid','positionOrder','laps','statusId']]
qualifying   = qualifying[['raceId','driverId','position']]
driver_standings  = driver_standings[['raceId','driverId','points','position','wins']]
constructor_standings  = constructor_standings[['raceId','constructorId','points','position','wins']]
pit_stops    = pit_stops[['raceId','driverId','stop','lap']]
drivers      = drivers[['driverId','dob','nationality','forename','surname']]
constructors = constructors[['constructorId','name','nationality']]
status       = status[['statusId','status']]

import os
os.makedirs('../data/processed', exist_ok=True)

# save new processed csv 
races.to_csv(output_path + 'races.csv', index=False)
results.to_csv(output_path + 'results.csv', index=False)
qualifying.to_csv(output_path + 'qualifying.csv', index=False)
driver_standings.to_csv(output_path + 'driver_standings.csv', index=False)
constructor_standings.to_csv(output_path + 'constructor_standings.csv', index=False)
pit_stops.to_csv(output_path + 'pit_stops.csv', index=False)
drivers.to_csv(output_path + 'drivers.csv', index=False)
constructors.to_csv(output_path + 'constructors.csv', index=False)
status.to_csv(output_path + 'status.csv', index=False)
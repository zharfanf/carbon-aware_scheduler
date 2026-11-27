Carbon-aware scheduler

## Goal 
Provide scheduler that is carbon aware to minimize carbon emissions while still meeting jobs' delay requirement

## Current progress
Carbon intensity can come from real hourly data for Great Britain (NESO) or a built-in synthetic curve. Jobs are still synthetic.

## Getting carbon data
``python fetch_uk_carbon.py 2024``

Downloads NESO's official [Historic GB Generation Mix](https://www.neso.energy/data-portal/historic-generation-mix) dataset and writes `data/uk_2024_hourly.csv` (hourly gCO2/kWh, UTC). Several years can be given at once.

## How to run
``python simulator.py [NumOfJobs]`` (synthetic carbon curve)

``python simulator.py 20 --carbon data/uk_2024_hourly.csv --day 2024-06-01``

Options:
- `--cores N`: parallel cores available each hour; each job uses one core (default 1)
- `--seed N`: job generator seed (default 42)
- `--threshold X`: Threshold policy cutoff in gCO2/kWh
- `--threshold-pct P`: cutoff as the P-th percentile of the day's carbon (default 30 with real data)
- `--out PATH`: output CSV (default `results.csv`)



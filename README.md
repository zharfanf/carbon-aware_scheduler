Carbon-aware scheduler

## Goal 
Provide scheduler that is carbon aware to minimize carbon emissions while still meeting jobs' delay requirement

## Current progress
Carbon intensity can come from the Electricity Maps API, historical data for Great Britain (NESO), or a built-in synthetic curve. Jobs are still synthetic.

## Getting carbon data

### Electricity Maps API
1. Get an API key from the [Electricity Maps portal](https://portal.electricitymaps.com).
2. Create a `.env` file in this folder containing `ELECTRICITYMAPS_API_KEY=your-key` (git ignores it).
3. Run `python fetch_electricitymaps.py DE 2024` to download a full year to `data/em_DE_2024_hourly.csv` (your plan must include past data).

Without a year, it adds the last 24 hours to `data/em_DE_hourly.csv`.

### Great Britain history (NESO, no key)
``python fetch_uk_carbon.py 2024``

Downloads NESO's official [Historic GB Generation Mix](https://www.neso.energy/data-portal/historic-generation-mix) dataset and writes `data/uk_2024_hourly.csv` (hourly gCO2/kWh, UTC). Several years can be given at once.

## How to run
``python simulator.py [NumOfJobs]`` (synthetic carbon curve)

``python simulator.py 20 --carbon data/uk_2024_hourly.csv --day 2024-06-01``

``python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01``

``python simulator.py 100 --cores 16 --carbon data/em_DE_hourly.csv --latest``

Every job runs under every policy, so total emissions are comparable. A job that cannot meet its deadline counts as a miss and runs late, in the first slot left free by the on-time jobs. Late jobs can run past midnight using the following hours in the carbon file; if there are none, the simulated day repeats.

Options:
- `--day YYYY-MM-DD`: UTC day to use from the carbon file
- `--latest`: use the newest 24 hours in the carbon file, arranged by UTC hour of day
- `--cores N`: parallel cores available each hour; each job uses one core (default 1)
- `--seed N`: job generator seed (default 42)
- `--arrival-model diurnal|poisson`: use class-specific arrival patterns (default) or a homogeneous Poisson process conditioned on the requested job count. Each job has an independent, uniform arrival hour in the simulated day in Poisson mode. Arrivals are independent of job type, and jobs arriving near midnight retain their full runtime and slack, so deadlines can extend into the next day.
- `--threshold X`: Threshold policy cutoff in gCO2/kWh
- `--threshold-pct P`: cutoff as the P-th percentile of the day's carbon (default 30 with real data)
- `--out PATH`: output CSV (default `results.csv`)

To compare arrival models with the same job count, seed, capacity, and carbon trace:

```sh
python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01 --out diurnal.csv
python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01 --arrival-model poisson --out poisson.csv
```



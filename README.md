Carbon-aware scheduler

## Goal 
Provide scheduler that is carbon aware to minimize carbon emissions while still meeting jobs' delay requirement

## Current progress
Carbon intensity comes from real hourly data (Electricity Maps for Germany, France and California; NESO for Great Britain) or a built-in synthetic curve. Jobs are still synthetic. Three policies are compared: FIFO (baseline), Threshold and Carbon-Min.

### Changes
- **Real carbon data.** `fetch_electricitymaps.py` and `fetch_uk_carbon.py` download hourly carbon intensity; 2024 is included in `data/` for DE, FR, US-CAL-CISO and GB.
- **Multiple cores.** `--cores N` replaces the single machine, which was so overloaded that most jobs missed their deadline under every policy.
- **Every job runs.** Missed jobs used to count as 0 gCO2, so a policy that dropped jobs looked greener. They now run late and their emissions count.
- **Continuous days.** Days share one timeline, so evening jobs keep their slack past midnight; a warm-up day is simulated first and not scored. `--days 363` runs a full year in a few seconds.
- **Local time.** Jobs arrive at local hours in the carbon zone's time zone; before, arrivals were in UTC, which put California's daytime jobs at night.
- **Forecasts.** Policies used to see the true future carbon intensity. They now decide on a forecast (by default, the same hour on the last observed day) and are scored on actual values. The Threshold cutoff is a percentile of that forecast rather than of the actual day.
- **Realistic slack.** `--slack realistic` uses slack values from published practice (see the table below); the original values remain as `--slack tight`.
- **Reserved cores.** `--reserve R` makes Threshold and Carbon-Min keep R cores free each hour for urgent jobs (Web, IoT), which flexible jobs were crowding out.

### Results so far
Full year 2024 (Jan 2 to Dec 29), 100 jobs per day, 16 cores, persistence forecast, seed 42. Each cell is emissions saved vs FIFO / share of deadlines missed.

Carbon-Min, realistic slack, by number of reserved cores (FIFO misses 1.5%):

| Zone | 0 reserved | 4 reserved | 6 reserved |
|---|---|---|---|
| Germany | 3.8% / 17.0% | 4.3% / 9.3% | 4.1% / 5.8% |
| France | 3.7% / 6.8% | 3.5% / 2.6% | 3.1% / 1.8% |
| California | 11.3% / 20.5% | 11.5% / 11.3% | 10.3% / 7.1% |
| Great Britain | 5.8% / 10.8% | 6.0% / 5.6% | 5.8% / 3.6% |

Findings:
- **Slack limits the savings most.** With `tight` slack (at most 4 h), the carbon-aware policies save only 0.6-2.5% because carbon mostly varies over a whole day. With `realistic` slack they save 3-12%.
- **Forecast error costs about half the savings** in Germany, France and Great Britain, but little in California, where the daily solar pattern repeats.
- **Flexible jobs crowd out urgent ones.** Without a reservation, misses rise to 7-20%, almost all Web and IoT. Reserving 6 of 16 cores cuts misses by about two thirds at a similar saving (slightly lower in California).
- **Threshold matches Carbon-Min** within about a point, with fewer misses.

These numbers come from one seed and one load level; they are a first look, not final results.

### Next steps
- Reserve more cores at busy times of day, or schedule hour by hour instead of booking slots when jobs arrive.
- Compare against the best possible schedule (an optimizer with perfect knowledge).
- Run several seeds and load levels, and report confidence intervals.

## Getting carbon data

### Electricity Maps API
1. Get an API key from the [Electricity Maps portal](https://portal.electricitymaps.com).
2. Create a `.env` file in this folder containing `ELECTRICITYMAPS_API_KEY=your-key` (git ignores it).
3. Run `python fetch_electricitymaps.py DE 2024` to download a full year to `data/em_DE_2024_hourly.csv` (your plan must include past data).

Without a year, it adds the last 24 hours to `data/em_DE_hourly.csv`.

### Great Britain history (NESO, no key)
``python fetch_uk_carbon.py 2024``

Downloads NESO's official [Historic GB Generation Mix](https://www.neso.energy/data-portal/historic-generation-mix) dataset and writes `data/uk_2024_hourly.csv` (hourly gCO2/kWh, UTC). Several years can be given at once.

## Setup
``pip install -r requirements.txt`` (time zone data; needed on Windows)

## How to run
``python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01 --days 7``

This scores 7 days starting 2024-06-01 with 100 jobs arriving per day. Without `--carbon`, a built-in synthetic curve is used: ``python simulator.py 20``.

How the simulation works:
- **Continuous days.** All days share one hourly timeline, so jobs and deadlines can run past midnight. One warm-up day is simulated first; its jobs occupy cores but are not scored.
- **Local time.** Jobs arrive at local hours of the day in the carbon zone's time zone (taken from the file name for DE, FR, US-CAL-CISO and the UK; otherwise pass `--tz`). Carbon data is in UTC.
- **Forecasts.** Policies decide using a carbon forecast issued when each job arrives; emissions are scored with the actual values. The default forecast repeats the same hour from the last observed day.
- **Every job runs.** A job that cannot meet its deadline counts as a miss and runs late, in the first slot left free by the on-time jobs, so total emissions are comparable across policies.

Options:
- `NUM_JOBS`: jobs arriving each day
- `--carbon CSV` and `--day YYYY-MM-DD`: carbon file and first scored day (local time)
- `--days N`: consecutive days to score (default 1)
- `--warmup N`: unscored days simulated first (default 1)
- `--tz ZONE`: time zone of job arrivals, e.g. `Europe/Berlin`
- `--forecast persistence|perfect|noisy`: what the policies see (default `persistence`); `--forecast-error 0.1` sets the relative error for `noisy`
- `--slack tight|realistic`: how long jobs may wait before they must start (default `tight`, see below)
- `--cores N`: parallel cores available each hour; each job uses one core (default 1)
- `--reserve R`: cores that Threshold and Carbon-Min keep free in every hour for urgent jobs (default 0); a flexible job uses them only if it would otherwise miss its deadline. FIFO ignores this.
- `--urgent-slack U`: jobs with at most U hours of slack count as urgent (default 1)
- `--seed N`: random seed (default 42); each day's jobs depend only on the seed and the day's position
- `--arrival-model diurnal|poisson` selects class-specific arrivals (default) or a homogeneous Poisson process conditioned on the daily job count. In Poisson mode each job independently draws a uniform local arrival hour from 0 through 23.
- `--threshold X`: Threshold policy cutoff in gCO2/kWh
- `--threshold-pct P`: cutoff as the P-th percentile of the forecast for the 24 h after each job arrives (default 30 with real data)
- `--out PATH`: per-job results CSV (default `results.csv`); times are hours since local midnight of the first scored day

To compare arrival models with the same job count, seed, capacity, and carbon trace, run both commands.

```sh
python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01 --out diurnal.csv
python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01 --arrival-model poisson --out poisson.csv
```

Slack profiles (hours a job may wait and still finish on time); runtimes and arrivals are the same in both:

| Type | Runtime | `tight` | `realistic` | Basis for `realistic` |
|---|---|---|---|---|
| Web | 2 h | 0-1 h | 0 | User-facing; Google's carbon-aware scheduler never shifts these |
| IoT | 1 h | 1 h | 0-1 h | Real-time data |
| DataAnalytics | 3 h | 0-2 h | 6-12 h | Nightly batch work, done by the next morning (Wiesner et al., Middleware 2021) |
| Multimedia | 1-2 h | 4 h | 12-24 h | Delay-tolerant batch work, done within a day (Radovanovic et al., 2021) |
| ML | 3 h | 4 h | 24-48 h | Training jobs; 24 h is the realistic slack in Sukprasert et al., EuroSys 2024 |

The scored days need complete carbon data. In zones east of UTC, the first local day of a file starts before the data does, so start from the second day.

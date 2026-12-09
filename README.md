Carbon-aware scheduler

## Goal 
Provide scheduler that is carbon aware to minimize carbon emissions while still meeting jobs' delay requirement

## Current progress
Carbon intensity comes from real hourly data (Electricity Maps for Germany, France and California; NESO for Great Britain) or a built-in synthetic curve. Jobs are still synthetic. Four policies are compared: FIFO (baseline), Threshold, Carbon-Min, and Hourly (Carbon-Min re-planned every hour).

### Changes
- **Real carbon data.** `fetch_electricitymaps.py` and `fetch_uk_carbon.py` download hourly carbon intensity; 2024 is included in `data/` for DE, FR, US-CAL-CISO and GB.
- **Multiple cores.** `--cores N` replaces the single machine, which was so overloaded that most jobs missed their deadline under every policy.
- **Tests and evaluation.** `tests/` (pytest, 133 tests) and `evaluate.py`, which runs every experiment over 4 zones, a full year and 5 seeds and draws the figures for the report.
- **Every job runs.** Missed jobs used to count as 0 gCO2, so a policy that dropped jobs looked greener. They now run late and their emissions count.
- **Continuous days.** Days share one timeline, so evening jobs keep their slack past midnight; a warm-up day is simulated first and not scored. `--days 363` runs a full year in a few seconds.
- **Local time.** Jobs arrive at local hours in the carbon zone's time zone; before, arrivals were in UTC, which put California's daytime jobs at night.
- **Forecasts.** Policies used to see the true future carbon intensity. They now decide on a forecast (by default, the same hour on the last observed day) and are scored on actual values. The Threshold cutoff is a percentile of that forecast rather than of the actual day.
- **Realistic slack.** `--slack realistic` uses slack values from published practice (see the table below); the original values remain as `--slack tight`.
- **Reserved cores.** `--reserve R` makes Threshold and Carbon-Min keep R cores free each hour for urgent jobs (Web, IoT), which flexible jobs were crowding out.
- **Profile forecast.** `--forecast profile`: the average of each hour over the last 7 days, plus the latest hour's difference from its average, fading by 2% an hour. It halves the error of the next few hours compared with "same as yesterday".
- **Hour-by-hour scheduling.** The `Hourly` policy books nothing on arrival. Every hour it plans all waiting jobs again on the newest forecast (tightest deadline first, each in its cleanest window) and starts those planned for now. An urgent job that arrives simply displaces a planned one, so Hourly needs no reserved cores.
- **Best possible schedule.** `optimal.py` solves a linear program that knows the actual carbon and every job in advance. Its emissions are a lower bound for any scheduler, so results can be read as a share of what is achievable.
- **Moving jobs between regions.** `spatial.py` gives each region its own data centre and jobs; flexible jobs may run in another region (urgent ones stay home), and a region keeps 6 cores free for its own urgent jobs when taking in others'.
- **Hold-out year.** 2023 data for all four zones, to check the results on a year the profile forecast was not tuned on (`python evaluate.py --year 2023`).

### Results so far
From `python evaluate.py`: full year 2024 (Jan 2 to Dec 29), 5 seeds, 100 jobs per day, 16 cores, realistic slack. Each cell is emissions saved vs FIFO / share of deadlines missed (means over seeds; standard deviations are at most 0.2 points).

| Zone | Naive evaluation | Before improvements | + profile forecast | + hour by hour | Best possible |
|---|---|---|---|---|---|
| Germany | 6.8% / 5.8% | 4.1% / 6.0% | 4.8% / 6.2% | 4.7% / 3.2% | 10.1% / 0% |
| France | 7.4% / 5.5% | 3.0% / 1.7% | 3.8% / 1.5% | 4.9% / 0.9% | 9.7% / 0% |
| Great Britain | 10.2% / 7.3% | 5.7% / 3.6% | 7.6% / 3.2% | 8.9% / 1.8% | 15.6% / 0% |
| California | 18.4% / 5.1% | 10.5% / 7.2% | 10.7% / 7.3% | 11.8% / 3.5% | 14.6% / 0% |

"Before improvements" is Carbon-Min deciding on arrival with yesterday's carbon as the forecast and 6 cores reserved; "+ hour by hour" is the Hourly policy with the profile forecast and no reserve; "Best possible" is the linear program that knows the future. FIFO misses 1.5%.

Moving flexible jobs between regions (Hourly with the profile forecast, each region 16 cores and 100 jobs per day):

| Regions | Time only | Region only | Region and time |
|---|---|---|---|
| Europe (DE, FR, GB) | 5.8% / 2.0% | 23.9% / 0.4% | 38.1% / 1.4% |
| All four | 7.5% / 2.4% | 23.5% / 0.4% | 35.2% / 1.7% |

Findings:
- **The naive evaluation overstated savings by 1.6-2.5x.** Counting missed jobs as 0 g and UTC arrival times inflated savings; the midnight cutoff hid some (evening jobs lost their slack). See `fig_pitfalls.png`.
- **The profile forecast halves the error a few hours ahead** (Germany 21.7% to 12.7% of the mean at 6 h, Great Britain 32.7% to 18.8%) and adds up to 3 points of savings. Its gain is smallest in California, where yesterday is already a good guess.
- **Hour-by-hour scheduling halves missed deadlines without reserved cores.** Because nothing is booked, an urgent job that arrives displaces a planned one. Reserving cores only hurts it: flexible jobs then wait until their last possible hour.
- **The best schedule misses no deadlines and saves 10-16%.** The improved scheduler reaches about half of that in Germany, France and Great Britain and 80% in California. Most of the gap is forecasting: the hourly scheduler with a perfect forecast gets within 1-3 points of the bound.
- **Moving jobs between regions saves far more than waiting.** Running flexible jobs where the grid is cleanest saves 24% with almost no delay, and 35-38% combined with time shifting, against 6-8% from time shifting alone. The limit is the clean region's spare capacity (France). This ignores the cost of moving data.
- **Slack limits the savings most.** With the same slack for every job and unlimited cores, a perfect forecast saves 19-38% at 24 h and 34-61% at a week; a forecast based on past days cannot use more than about 24 h.
- **Busy cores leave little room.** Savings fall towards zero and misses rise to 10-23% as utilisation approaches 90%.
- **The results hold on 2023**, a year the profile forecast was not tuned on (`results/eval_2023/`): the improvements raise savings from 2.3-6.8% to 3.8-7.4% and cut misses roughly in half; the best possible is 9-13%.

Jobs are synthetic and carbon intensity is the average, not the marginal, so these are estimates for this model.

### Next steps
- Count the cost of moving jobs between regions (data transfer, latency).
- Stop Hourly from postponing jobs for tiny forecast gains (start now unless later is clearly cleaner).
- Give job types different power draws (e.g. GPU-heavy ML jobs).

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
``pip install -r requirements.txt`` (time zone data, needed on Windows; matplotlib for figures; scipy for the best-possible bound; pytest for tests)

## Tests
``python -m pytest``

The tests in `tests/` cover the policies (cleanest window, deadlines, reserved cores, never using more cores than exist), the job generator (fixed output for a fixed seed, slack ranges), the forecasts (none looks at the future; the profile is exact for a repeating day), hour-by-hour scheduling (urgent arrivals displace planned jobs; with plentiful cores it matches Carbon-Min), time zones and daylight saving, and whole simulation runs.

## Evaluation for the report
``python evaluate.py``

This runs every experiment over the four zones for the full year with 5 seeds (about 40 minutes, using all CPU cores), prints tables, and writes CSVs and figures to `results/eval/`. Each experiment changes one thing from the base setup, which is the design before the improvements: 100 jobs per day, 16 cores, 6 reserved, realistic slack, persistence forecast, Threshold and Carbon-Min.

| Experiment | What changes | Figure |
|---|---|---|
| `pitfalls` | naive evaluation (UTC arrivals, perfect forecast, slack ending at midnight, missed jobs dropped), fixed one step at a time | `fig_pitfalls.png` |
| `reserve` | 0 to 10 reserved cores: savings against missed deadlines | `fig_reserve.png` |
| `slack` | the same slack for every job, 0 h to a week, with 1000 cores (perfect and persistence forecasts) | `fig_slack.png` |
| `forecast` | perfect, noisy (10/20/30% error), profile and persistence forecasts | `fig_forecast.png` |
| `load` | 50 to 175 jobs per day, Carbon-Min and Hourly | `fig_load.png` |
| `improve` | profile forecast and hour-by-hour scheduling, alone and together (Hourly reserves no cores) | `fig_improve.png` |
| `accuracy` | no simulation: forecast error by hours ahead, persistence vs profile | `fig_forecast_accuracy.png` |
| `bound` | the best possible schedule (linear program, future known; about 2 min per solve) | added to `fig_improve.png` |
| `spatial` | moving flexible jobs between regions: Europe (DE, FR, GB) and all four | `fig_spatial.png` |
| `timeline` | figure only: two days in California, when each policy runs jobs | `fig_timeline.png` |

`fig_daily_profile.png` shows the average daily carbon curve in each zone. Savings are against FIFO on the same jobs; error bars and `_sd` columns are the standard deviation over seeds.

Useful options: `--quick` (4 weeks, 2 seeds, a few minutes), `--only pitfalls reserve`, `--seeds N`, `--plot-only` (redraw figures from saved CSVs), `--year 2023` (another year of data; results go to `results/eval_2023/`).

## How to run
``python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01 --days 7``

This scores 7 days starting 2024-06-01 with 100 jobs arriving per day. Without `--carbon`, a built-in synthetic curve is used: ``python simulator.py 20``.

How the simulation works:
- **Continuous days.** All days share one hourly timeline, so jobs and deadlines can run past midnight. One warm-up day is simulated first; its jobs occupy cores but are not scored.
- **Local time.** Jobs arrive at local hours of the day in the carbon zone's time zone (taken from the file name for DE, FR, US-CAL-CISO and the UK; otherwise pass `--tz`). Carbon data is in UTC.
- **Forecasts.** Policies decide using a carbon forecast issued when each job arrives (Hourly: issued every hour); emissions are scored with the actual values. The default forecast repeats the same hour from the last observed day.
- **Every job runs.** A job that cannot meet its deadline counts as a miss and runs late, in the first slot left free by the on-time jobs, so total emissions are comparable across policies.

Options:
- `NUM_JOBS`: jobs arriving each day
- `--carbon CSV` and `--day YYYY-MM-DD`: carbon file and first scored day (local time)
- `--days N`: consecutive days to score (default 1)
- `--warmup N`: unscored days simulated first (default 1)
- `--tz ZONE`: time zone of job arrivals, e.g. `Europe/Berlin`
- `--forecast persistence|profile|perfect|noisy`: what the policies see (default `persistence`; `profile` is more accurate, see above); `--forecast-error 0.1` sets the relative error for `noisy`
- `--policies P ...`: policies to compare with FIFO (default `Threshold Carbon-Min Hourly`)
- `--slack tight|realistic|HOURS`: how long jobs may wait before they must start (default `tight`, see below), or the same number of hours for every job
- `--cores N`: parallel cores available each hour; each job uses one core (default 1)
- `--reserve R`: cores that Threshold and Carbon-Min keep free in every hour for urgent jobs (default 0); a flexible job uses them only if it would otherwise miss its deadline. FIFO and Hourly ignore this.
- `--urgent-slack U`: jobs with at most U hours of slack count as urgent (default 1)
- `--seed N`: random seed (default 42); each day's jobs depend only on the seed and the day's position
- `--threshold X`: Threshold policy cutoff in gCO2/kWh
- `--threshold-pct P`: cutoff as the P-th percentile of the forecast for the 24 h after each job arrives (default 30 with real data)
- `--drop-misses`, `--midnight-cutoff`: bring back the old, naive behaviour (missed jobs never run and count as 0 g; slack ends at local midnight), for comparison only
- `--out PATH`: per-job results CSV (default `results.csv`); times are hours since local midnight of the first scored day

Slack profiles (hours a job may wait and still finish on time); runtimes and arrivals are the same in both:

| Type | Runtime | `tight` | `realistic` | Basis for `realistic` |
|---|---|---|---|---|
| Web | 2 h | 0-1 h | 0 | User-facing; Google's carbon-aware scheduler never shifts these |
| IoT | 1 h | 1 h | 0-1 h | Real-time data |
| DataAnalytics | 3 h | 0-2 h | 6-12 h | Nightly batch work, done by the next morning (Wiesner et al., Middleware 2021) |
| Multimedia | 1-2 h | 4 h | 12-24 h | Delay-tolerant batch work, done within a day (Radovanovic et al., 2021) |
| ML | 3 h | 4 h | 24-48 h | Training jobs; 24 h is the realistic slack in Sukprasert et al., EuroSys 2024 |

The scored days need complete carbon data. In zones east of UTC, the first local day of a file starts before the data does, so start from the second day.

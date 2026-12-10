# Carbon-aware workloads scheduler

Gautham Iyer, Dylan Nguyen, Soliyana Shikur, Faishal Zharfan

## Goal
Reduce the carbon emissions of deferrable batch jobs by running them when the grid is cleaner, while still meeting each job's deadline. The research question is **how much carbon temporal shifting can save once the evaluation is realistic (forecasts instead of foresight, real grids, a full year, contention for cores), and what the savings cost in delay and missed deadlines.**

Working hypothesis (stated for the model in this repository, not for production systems): a scheduler that re-plans every hour on a forecast saves roughly 5-12% of emissions against immediate execution on four grids, much less than naive evaluations suggest, with fewer missed deadlines than a scheduler that decides once on arrival.

## Repository layout
| Path | What it is |
|---|---|
| `simulator.py` | Simulation core and command-line entry point (`simulate`, `summarize`) |
| `scheduler.py` | Policies: FIFO, Threshold, Carbon-Min, Hourly, Pausable |
| `generate_jobs.py` | Synthetic job generator (five job types, slack profiles) |
| `check_classes.py` | Sanity check of the generator's job types against the post-hoc classifier (the classifier must not change) |
| `traces.py` | Replays real jobs from a Parallel Workloads Archive log |
| `learned.py` | Learned carbon forecast (refitted weekly, never sees the future) |
| `optimal.py` | Best possible schedule (linear program), a lower bound on emissions |
| `spatial.py` | Moving flexible jobs between regions, with transfer costs |
| `evaluate.py` | Every experiment for the report, with tables and figures |
| `significance.py` | Paired significance tests over the saved runs |
| `extra_eval.py` | Block-bootstrap intervals, paired policy comparisons, monthly and per-job-type breakdowns |
| `fetch_electricitymaps.py`, `fetch_uk_carbon.py` | Download hourly carbon intensity |
| `data/`, `results/`, `tests/` | Carbon CSVs and traces; saved outputs; pytest suite |

## Current progress
Carbon intensity comes from real hourly data (Electricity Maps for Germany, France, California, Norway and Poland; NESO for Great Britain) or a built-in synthetic curve. Jobs are synthetic by default, or real jobs from a cluster log (Parallel Workloads Archive). Five policies are compared: FIFO (baseline), Threshold, Carbon-Min, Hourly (Carbon-Min re-planned every hour) and Pausable (Hourly, with pause and resume).

### Changes
- **Real carbon data.** `fetch_electricitymaps.py` and `fetch_uk_carbon.py` download hourly carbon intensity; 2023 and 2024 are in `data/` for DE, FR, US-CAL-CISO and GB, and for NO-NO1 and PL (spatial experiments only).
- **Multiple cores.** `--cores N` replaces the single machine, which was so overloaded that most jobs missed their deadline under every policy.
- **Tests and evaluation.** `tests/` (pytest, 188 tests) and `evaluate.py`, which runs every experiment over 4 zones, a full year and 5 seeds and draws the figures for the report.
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
- **Cost of moving jobs.** A job moved to another region now waits for its input data to arrive, and sending the data uses network energy, charged at the two regions' carbon intensity. The scheduler weighs that cost against the carbon it saves. Data sizes per job type are assumptions, so the `movecost` experiment tries free, realistic (1 h, 1-10 GB) and heavy (3 h, 5x the data) transfers.
- **Pause and resume.** The `Pausable` policy lets flexible jobs stop at the end of any hour and continue later, as batch jobs that checkpoint can. Each resume costs 6 minutes of extra energy, so a job pauses only when that pays. Urgent jobs still run without a break. The best-possible bound has a matching version that allows pausing.
- **Norway and Poland.** 2023-2024 data for Norway (Oslo area, hydro, about 26 g/kWh) and Poland (coal, about 670 g/kWh), used in the spatial experiments to show how the grid mix changes what moving work can save.
- **Moving jobs, improved.** The multi-region scheduler can use the learned forecast and pause and resume. A pausable job that moves stays in the region it moved to, and one that has started stays put.
- **Learned forecast.** `--forecast learned`: a linear model for each number of hours ahead, using the profile, yesterday's value, the latest anomaly and weekends. It is refitted every week on the last 8 weeks, so it never sees the future (`learned.py`).
- **Real job traces.** `--trace FILE` replays real jobs from a [Parallel Workloads Archive](https://www.cs.huji.ac.il/labs/parallel/workload/) log (`traces.py`) instead of synthetic ones. Jobs keep their weekday, hour of day, run time and processor count; jobs may now use several cores. See "Real job traces" below.
- **How much history the forecast needs.** The profile forecast's 7 days is now a setting (`profile_days`). The `history` experiment tries 1, 2, 3, 5, 7 and 14 days, and `spatial_history` does the same when jobs can move between regions.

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

(These two tables come from the run before the latest changes; moving data was still free. A full re-run with transfer costs, pause and resume, the learned forecast and Norway and Poland is in progress.)

Findings:
- **The naive evaluation overstated savings by 1.6-2.5x.** Counting missed jobs as 0 g and UTC arrival times inflated savings; the midnight cutoff hid some (evening jobs lost their slack). See `fig_pitfalls.png`.
- **The profile forecast halves the error a few hours ahead** (Germany 21.7% to 12.7% of the mean at 6 h, Great Britain 32.7% to 18.8%) and adds up to 3 points of savings. Its gain is smallest in California, where yesterday is already a good guess.
- **Hour-by-hour scheduling halves missed deadlines without reserved cores.** Because nothing is booked, an urgent job that arrives displaces a planned one. Reserving cores only hurts it: flexible jobs then wait until their last possible hour.
- **The best schedule misses no deadlines and saves 10-16%.** The improved scheduler reaches about half of that in Germany, France and Great Britain and 80% in California. Most of the gap is forecasting: the hourly scheduler with a perfect forecast gets within 1-3 points of the bound.
- **Moving jobs between regions saves far more than waiting.** Running flexible jobs where the grid is cleanest saves 24% with almost no delay, and 35-38% combined with time shifting, against 6-8% from time shifting alone. The limit is the clean region's spare capacity (France). These figures assume moving data is free; see below for the cost.
- **Slack limits the savings most.** With the same slack for every job and unlimited cores, a perfect forecast saves 19-38% at 24 h and 34-61% at a week; a forecast based on past days cannot use more than about 24 h.
- **Busy cores leave little room.** Savings fall towards zero and misses rise to 10-23% as utilisation approaches 90%.
- **The results hold on 2023**, a year the profile forecast was not tuned on (`results/eval_2023/`): the improvements raise savings from 2.3-6.8% to 3.8-7.4% and cut misses roughly in half; the best possible is 9-13%.

#### Significance (2024, full year)
Paired tests from `python significance.py` (pooled over the four zones, 20 pairs; differences in percentage points with 95% confidence intervals; * Holm-adjusted p < 0.05, ** p < 0.01, *** p < 0.001):

| Comparison | CO2 saved | Missed deadlines |
|---|---|---|
| profile vs yesterday forecast (Carbon-Min) | +0.89 [0.58, 1.21] *** | -0.04 [-0.16, 0.08] |
| hour by hour vs on arrival (profile) | +0.84 [0.58, 1.10] *** | -2.22 [-2.81, -1.62] *** |
| learned vs profile forecast (Hourly) | +0.69 [0.47, 0.90] *** | -0.22 [-0.29, -0.16] *** |
| pause and resume vs not (learned) | -0.01 [-0.07, 0.05] | -1.23 [-1.47, -0.99] *** |
| 7 vs 1 days of history (Hourly) | +1.50 [0.97, 2.02] *** | +0.20 [0.09, 0.31] ** |
| 14 vs 7 days of history (Hourly) | +0.25 [0.19, 0.32] *** | -0.03 [-0.08, 0.02] |
| moving in Europe: region and time vs time only (5 pairs) | +31.8 [31.7, 32.0] *** | +0.55 [0.44, 0.66] ** |
| moving: realistic vs free transfers (5 pairs) | -0.53 [-0.62, -0.44] *** | +1.09 [1.00, 1.20] *** |
| moving: heavy vs realistic transfers (5 pairs) | -10.5 [-10.6, -10.5] *** | +2.04 [1.97, 2.10] *** |

Every improvement to the forecast or the scheduler is significant, though each is under 1 point. Pause and resume does not change the CO2 saved but cuts missed deadlines by 1.2 points. A 14-day profile is significantly better than 7 days, but only by 0.25 points. The comparisons with the bound, the spatial improvements and the trace are added when those runs finish.

#### Policy comparison with confidence intervals (`extra_eval.py`)
Full year 2024, 3 seeds, profile forecast, 16 cores, realistic slack. Intervals are 95% block bootstrap over weeks, so they reflect week-to-week variation of the grid and not only the job seeds. (`evaluate.py` uses 5 seeds, so its figures differ by about 0.1 point.)

| Zone | Policy | CO2 saved vs FIFO | Missed | Mean delay | p95 delay |
|---|---|---|---|---|---|
| Germany | Threshold | 4.5% [3.6, 5.5] | 5.8% | 6.1 h | 22 h |
| | Carbon-Min | 4.8% [3.9, 5.8] | 6.2% | 7.6 h | 26 h |
| | Hourly | 4.7% [3.7, 5.7] | 3.2% | 8.8 h | 37 h |
| France | Threshold | 3.7% [3.1, 4.3] | 1.4% | 5.0 h | 16 h |
| | Carbon-Min | 3.9% [3.1, 4.6] | 1.6% | 6.9 h | 34 h |
| | Hourly | 4.9% [4.1, 5.7] | 0.9% | 7.7 h | 37 h |
| Great Britain | Threshold | 7.3% [6.4, 8.2] | 3.0% | 5.4 h | 20 h |
| | Carbon-Min | 7.6% [6.7, 8.5] | 3.3% | 7.2 h | 33 h |
| | Hourly | 8.9% [7.8, 10.0] | 1.9% | 8.0 h | 36 h |
| California | Threshold | 10.0% [9.1, 11.0] | 6.6% | 6.6 h | 22 h |
| | Carbon-Min | 10.6% [9.7, 11.6] | 7.3% | 7.7 h | 25 h |
| | Hourly | 11.7% [10.7, 12.8] | 3.5% | 8.9 h | 40 h |

**Paired differences** (same weeks and jobs, so grid conditions cancel; percentage points, 95% intervals, * = interval excludes 0):

| Zone | Hourly - Carbon-Min, CO2 saved | Hourly - Carbon-Min, missed | Carbon-Min - Threshold, CO2 saved |
|---|---|---|---|
| Germany | -0.12 [-0.32, +0.07] | -2.97 [-3.29, -2.64] * | +0.31 [+0.11, +0.50] * |
| France | +1.06 [+0.83, +1.31] * | -0.71 [-0.99, -0.43] * | +0.18 [-0.22, +0.55] |
| Great Britain | +1.29 [+0.92, +1.64] * | -1.45 [-1.72, -1.17] * | +0.28 [-0.06, +0.67] |
| California | +1.08 [+0.86, +1.31] * | -3.82 [-4.03, -3.60] * | +0.59 [+0.40, +0.80] * |

- **Re-planning every hour is what helps.** Hourly misses fewer deadlines than Carbon-Min in every zone and saves about 1 point more in France, Great Britain and California; in Germany the savings are equal. Carbon-Min beats the simple Threshold policy by only 0.2-0.6 points, and misses slightly more deadlines than it in every zone.
- **Hourly pays for this in delay:** mean 8-9 h against 5-7 h for Threshold. Per extra hour of delay, Threshold saves the most carbon (about 1.0 g in Germany and 1.2 g in California per extra job-hour).
- 12 paired tests per metric are run without multiple-comparison correction; treat intervals that barely clear zero (Germany Carbon-Min vs Threshold, France Carbon-Min vs Threshold misses) with caution.

**Seasonality (Hourly, CO2 saved vs FIFO by month, 2024):**

| Month | DE | FR | GB | CA |
|---|---|---|---|---|
| Jan | 1.8 | 3.7 | 7.7 | 7.0 |
| Feb | 3.2 | 3.6 | 9.1 | 10.7 |
| Mar | 4.9 | 3.8 | 8.0 | 12.4 |
| Apr | 6.0 | 3.8 | 7.2 | 16.5 |
| May | 7.3 | 5.6 | 6.4 | 16.8 |
| Jun | 8.1 | 5.2 | 5.6 | 16.1 |
| Jul | 9.4 | 7.1 | 8.2 | 10.4 |
| Aug | 10.0 | 6.3 | 8.8 | 13.6 |
| Sep | 4.3 | 6.0 | 9.9 | 12.1 |
| Oct | 3.2 | 8.1 | 12.6 | 11.0 |
| Nov | 1.7 | 6.4 | 10.9 | 12.0 |
| Dec | 0.9 | 3.1 | 10.0 | 9.1 |

The solar-heavy grids (Germany, California) save most in spring and summer; wind-heavy Great Britain saves most in autumn and winter. Germany's annual 4.7% hides a range from 0.9% to 10.0%, so a single day or month is a poor basis for a claim.

**Grid variability.** Zones ordered by mean daily range of carbon intensity (California 0.83, Great Britain 0.77, Germany 0.57, France 0.47) match the order of Carbon-Min and Threshold savings; the coefficient of variation does not (France is highest at 0.50 but saves least), because it includes slow seasonal swings that 24-48 h of slack cannot use. With four zones this is consistent with, not proof of, the explanation.

**Who saves the carbon (by job type).** DataAnalytics, Multimedia and ML are 59-64% of FIFO emissions and carry nearly all of the savings; IoT saves under 1.2% and Web is flat or negative. So about 40% of emissions cannot be shifted. Web jobs (no slack) miss 4-21% of deadlines under Carbon-Min and 2-10% under Hourly, because flexible jobs crowd into the clean hours. Under Hourly, ML jobs save less than under Carbon-Min and are slightly worse than FIFO in Germany (-2.2%) and California (-3.9%), while DataAnalytics provides 89% and 93% of the saving there. This is not yet explained (see Known issues).

#### Latest additions
The forecast-error numbers below are final (full years 2024 and 2023). The others are **preliminary**: they come from short test runs (2-4 weeks, 1-2 seeds) and will be replaced by the full-year run.

**Learned forecast** (mean absolute error, % of each zone's mean, 2024):

| Zone | Profile 6 h | Learned 6 h | Profile 24 h | Learned 24 h |
|---|---|---|---|---|
| Germany | 12.7 | 12.5 | 20.5 | 20.4 |
| France | 15.9 | 15.6 | 18.9 | 20.4 |
| Great Britain | 18.8 | 18.8 | 30.4 | 30.9 |
| California | 8.6 | 8.2 | 10.3 | 10.2 |

The learned forecast is better 1-6 hours ahead but no better a day ahead, and slightly worse in 2023. The length of its training window (4 weeks to a year) changes the error by under 1 point. Carbon history alone has little more to give; the remaining error is mostly weather.

**Days of history in the profile forecast** (error averaged over the four zones, % of the zone's mean):

| Days averaged | 1 h | 6 h | 12 h | 24 h | 24 h, 2023 |
|---|---|---|---|---|---|
| 1 (= same as yesterday) | 21.1 | 21.1 | 21.1 | 21.1 | 19.1 |
| 2 | 14.1 | 17.1 | 18.9 | 20.9 | 19.1 |
| 3 | 10.6 | 15.5 | 18.1 | 20.6 | 18.9 |
| 5 | 7.6 | 14.4 | 17.6 | 20.3 | 18.6 |
| 7 (default) | 6.1 | 14.0 | 17.3 | 20.0 | 18.4 |
| 14 | 4.8 | 13.8 | 17.1 | 20.1 | 18.5 |

Fewer days is worse in every zone, Great Britain included, and 7 days is where it levels off; 2023 agrees. With 1 day the profile equals yesterday's value, so the correction from the latest hour is always zero.

Preliminary findings:
- **Pause and resume mostly helps deadlines, not carbon.** On a month of Great Britain data with a perfect forecast, Pausable saves the same 14.5% as Hourly but misses 0.2% of deadlines instead of 1.3%. Jobs here run only 1-3 hours, so splitting them gains little: the best possible schedule with pausing saves only 0.2 points more than without.
- **Transfer costs reduce, but do not remove, the gain from moving jobs.** In Europe, moving in both region and time saved 36.6% with free transfers, 35.9% with realistic ones (about 5% of emissions spent sending data) and 25.6% with heavy ones (about 20%).
- **A hydro grid and a coal grid make moving even more valuable.** Adding Norway and Poland to Europe raised the saving from moving in region and time from about 32% to 42%, and Poland with Norway alone reached 42%.
- **When jobs can move, the forecast matters little.** In Europe, moving in region and time saved about 32% whether the profile forecast averaged 1 or 14 days, and the learned forecast and pausing together added under 2 points. The gap between regions dominates.

- **Real HPC jobs leave less room than synthetic ones.** Four weeks of the HPC2N log (March, German carbon data, profile forecast) on its real 240 processors: Hourly saves 2.0% and Pausable 2.2%, and every policy misses many deadlines (FIFO 24%) because the cluster is busy and run times are rounded up to whole hours. With 360 processors, Hourly saves 4.4% and Pausable 4.8% (misses 10.2% and 7.7%, against 10.5% for FIFO). Long HPC jobs give pause and resume more to work with than our 1-3 hour synthetic jobs. This matches Sukprasert et al. (EuroSys 2024), who found small gains from shifting real workloads in time.
- **The bounds and moving between regions also work with real jobs.** On two weeks of the HPC2N log in Germany with 360 processors and a perfect forecast, the best possible schedule saves 4.7% (7.7% if jobs may pause), against 3.8% for Hourly and 5.3% for Pausable. Replaying the log in Germany, France and Great Britain (a different week in each) and moving jobs in region and time saves 51% (52% with pausing; about 2% of emissions spent sending data), against 2.6% from time shifting alone. Unlike with synthetic jobs, moving raises missed deadlines (10.6% for FIFO, 17% when moving), because the many-core jobs moved to France fill its spare cores.

Carbon intensity is the average, not the marginal, so these are estimates for this model.

### Known issues and open questions
- **Hourly on ML jobs.** Hourly is worse than FIFO on ML jobs in Germany and California but better than Carbon-Min elsewhere; cause unknown. Candidates: planning tightest deadlines first leaves ML the dirtier windows, or re-planning beyond the forecast's useful 24 h horizon drifts jobs later.
- **Urgent jobs are displaced.** Flexible jobs that start in clean hours hold cores, so Web jobs (no slack) miss deadlines. FIFO's per-type miss rate is not yet recorded as a baseline.
- **Baselines are incomplete.** No Random-deferral baseline; the Threshold percentile is fixed at 30 and not swept; Carbon-Min is close to the Wait AWhile policy of Wiesner et al. but not an exact reimplementation.
- **Preliminary numbers.** Everything under "Latest additions" except the forecast-error tables comes from short runs (2-4 weeks, 1-2 seeds) and must be replaced by full-year runs before it is quoted.
- **Zone pooling.** `significance.py` pools zones as independent pairs, but zones share job seeds; pooled p-values are indicative only.

### Limitations of the model
Average (not marginal) carbon intensity; constant 0.1 kW per core and no idle or embodied carbon; hourly resolution and run times rounded up to whole hours; synthetic job mix and slack values taken from the literature, not measured; assumed data sizes for moving jobs; one real trace (HPC2N, 2002-2006); forecast settings tuned on 2024 (2023 is the hold-out).

### Next steps
- Run the Random baseline and a Threshold percentile sweep; add FIFO to the per-type table.
- Diagnose Hourly on ML jobs; stop Hourly from postponing jobs for tiny forecast gains (start now unless later is clearly cleaner).
- Replace the preliminary results with full-year runs.
- Use weather forecasts (wind, sun) in the learned forecast; carbon history alone has little more to give.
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

## Real job traces
Jobs can come from a real cluster's accounting log instead of `generate_jobs.py`. The loader reads the Standard Workload Format (SWF) used by the [Parallel Workloads Archive](https://www.cs.huji.ac.il/labs/parallel/workload/logs.html). The tested log is HPC2N Seth: a 240-processor Linux cluster in Sweden, July 2002 to January 2006, 202,871 jobs in the cleaned version. Download it into `data/traces/`:

``curl -L -o data/traces/HPC2N-2002-2.2-cln.swf.gz https://www.cs.huji.ac.il/labs/parallel/workload/l_hpc2n/HPC2N-2002-2.2-cln.swf.gz``

Then run, for example:

``python simulator.py 1 --trace data/traces/HPC2N-2002-2.2-cln.swf.gz --carbon data/em_DE_2024_hourly.csv --day 2024-03-04 --days 28 --cores 240 --forecast profile``

How a log is replayed (`traces.py`):
- **Dates.** The log is from other years than the carbon data, so trace day k becomes simulated day k, starting on the same weekday. Each job keeps its local hour of day, moved to the carbon zone's time zone.
- **Whole hours.** A job arrives in the hour it was submitted and runs for its run time rounded up. This makes the cluster busier than it really was: a 3-minute job holds its processors for a full hour. Use more `--cores` than the real machine to offset it.
- **Cores and power.** A job uses as many cores as it had processors (at most `--cores`), and draws 0.1 kW per core. Savings in % do not depend on the power.
- **Slack.** Logs do not record deadlines. `--trace-slack stretch` (default) lets a job finish up to `--trace-stretch` (default 2) times its run time after it arrives, at most 48 h later. `--trace-slack wait` gives each job the time it actually waited in the queue on the real machine.
- **Bounds and moving between regions.** Trace jobs work in the best-possible bound (with and without pausing) and in `spatial.py`. A moved trace job sends 2 GB per core it uses (assumed). When several regions replay the same log, give each a different `trace_skip_days` so they get different weeks of jobs.

In `evaluate.py`, the `trace`, `trace_bound` and `trace_spatial` experiments use this log with 360 cores (1.5 times the real 240, to offset the rounding up to hours). The log is fixed, so instead of seeds the year is split into 4 quarters, each replaying a different part of the log; tables give the mean and standard deviation over the quarters.

Other logs in the archive use the same format and should load the same way; only HPC2N has been tested.

**Please cite** when using the archive or this log:
- Dror G. Feitelson, Dan Tsafrir and David Krakov, "Experience with using the Parallel Workloads Archive". *Journal of Parallel and Distributed Computing* 74(10), pp. 2967-2982, October 2014. [Archive](https://www.cs.huji.ac.il/labs/parallel/workload/)
- The HPC2N workload log was graciously provided by Ake Sandgren (HPC2N, Umeå University); Michael Jack is credited with getting it to the archive. [Log page](https://www.cs.huji.ac.il/labs/parallel/workload/l_hpc2n/index.html)

## Setup
``pip install -r requirements.txt`` (time zone data, needed on Windows; matplotlib for figures; scipy for the best-possible bound; pytest for tests)

## Tests
``python -m pytest``

The tests in `tests/` cover the policies (cleanest window, deadlines, reserved cores, never using more cores than exist), the job generator (fixed output for a fixed seed, slack ranges), the forecasts (none looks at the future; the profile is exact for a repeating day), hour-by-hour scheduling (urgent arrivals displace planned jobs; with plentiful cores it matches Carbon-Min), pause and resume (cleanest hours, resume overhead, urgent jobs never pause), the bounds, moving costs (they lower the saving; prohibitive costs keep jobs home), the learned forecast (no look-ahead; learns a weekly pattern), trace loading (SWF parsing, weekday and hour mapping, rounding, slack rules) and jobs that use several cores, time zones and daylight saving, and whole simulation runs.

## Evaluation for the report
``python evaluate.py``

This runs every experiment over the four zones for the full year with 5 seeds (about 40 minutes, using all CPU cores), prints tables, and writes CSVs and figures to `results/eval/`. Each experiment changes one thing from the base setup, which is the design before the improvements: 100 jobs per day, 16 cores, 6 reserved, realistic slack, persistence forecast, Threshold and Carbon-Min.

| Experiment | What changes | Figure |
|---|---|---|
| `pitfalls` | naive evaluation (UTC arrivals, perfect forecast, slack ending at midnight, missed jobs dropped), fixed one step at a time | `fig_pitfalls.png` |
| `reserve` | 0 to 10 reserved cores: savings against missed deadlines | `fig_reserve.png` |
| `slack` | the same slack for every job, 0 h to a week, with 1000 cores (perfect and persistence forecasts) | `fig_slack.png` |
| `forecast` | perfect, noisy (10/20/30% error), profile, learned and persistence forecasts | `fig_forecast.png` |
| `load` | 50 to 175 jobs per day, Carbon-Min and Hourly | `fig_load.png` |
| `improve` | profile and learned forecasts, hour-by-hour scheduling and pause and resume, alone and together (Hourly and Pausable reserve no cores) | `fig_improve.png` |
| `accuracy` | no simulation: forecast error by hours ahead, persistence vs profile vs learned | `fig_forecast_accuracy.png` |
| `history` | how many past days the profile forecast averages (1 to 14): forecast error and the Hourly policy's savings | `fig_history.png` |
| `bound` | the best possible schedule, with and without pausing (linear program, future known; a few minutes per solve) | added to `fig_improve.png` |
| `spatial` | moving flexible jobs between regions, with realistic transfer costs: Europe (DE, FR, GB), all four, Europe with Norway and Poland, and Poland with Norway | `fig_spatial.png` |
| `movecost` | moving jobs in Europe with free, realistic and heavy transfer costs | `fig_movecost.png` |
| `spatial_improve` | moving jobs in Europe with the profile, learned and perfect forecasts, with and without pause and resume | `fig_spatial_improve.png` |
| `spatial_history` | moving jobs in Europe, profile forecast averaging 1 to 14 days | `fig_spatial_history.png` |
| `trace` | real jobs (HPC2N log, 360 cores): the policies and forecasts of `improve`, and slack = the real queue wait | `fig_trace.png` |
| `trace_bound` | the best possible schedule for the real jobs, with and without pausing | added to `fig_trace.png` |
| `trace_spatial` | moving the real jobs between Germany, France and Great Britain (each replays a different week of the log), with and without pausing | `fig_trace_spatial.png` |
| `stats` | no simulation: paired significance tests between configurations, from the saved runs (`significance.py`; also `python significance.py [folder]`) | `stats_tests.csv` |
| `summary` | figures only: the whole story per zone, savings against misses, 2023 vs 2024 | `fig_headline.png`, `fig_tradeoff.png`, `fig_holdout.png` |
| `timeline` | figure only: two days in California, when each policy runs jobs | `fig_timeline.png` |

**Significance.** Configurations are compared on paired runs: the same seed (or, for the trace, quarter) and zone give both the same jobs and carbon, so only the policy or setting differs. For each comparison, `stats` reports the mean difference in percentage points with a 95% confidence interval and a two-sided paired t-test, per zone (5 pairs) and pooled over zones (20 pairs), with p-values Holm-adjusted for the number of comparisons. Pooling treats zones as independent, which they are not quite (same jobs, different carbon), so pooled p-values are indicative.

**Extra analysis (`extra_eval.py`).** Runs the simulator directly and writes `results/extra/`:

``python extra_eval.py --policies Threshold Carbon-Min Hourly`` (full year, 3 seeds; add `--quick` for 28 days, `--threshold-sweep` for a Threshold percentile sweep; Pausable is slow, so leave it out for quick looks)

| Output | Content |
|---|---|
| `headline.csv` | Saving vs FIFO with a 95% block-bootstrap interval (weekly blocks), missed deadlines, mean and p95 delay, grams saved per extra hour of delay, grid variability |
| `paired.csv` | Policy-vs-policy differences in saving and missed deadlines with paired block-bootstrap intervals |
| `monthly.csv` | Saving by month and zone |
| `by_type.csv` | Saving, share of emissions and missed deadlines per job type |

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
- `--forecast persistence|profile|learned|perfect|noisy`: what the policies see (default `persistence`; `profile` and `learned` are more accurate, see above); `--forecast-error 0.1` sets the relative error for `noisy`
- `--policies P ...`: policies to compare with FIFO (default `Threshold Carbon-Min Hourly Pausable`)
- `--trace SWF`, `--trace-slack stretch|wait`, `--trace-stretch X`: real jobs from a Parallel Workloads Archive log (see "Real job traces"); `NUM_JOBS` and `--slack` are then ignored
- `--slack tight|realistic|HOURS`: how long jobs may wait before they must start (default `tight`, see below), or the same number of hours for every job
- `--cores N`: parallel cores available each hour; each job uses one core (default 1)
- `--reserve R`: cores that Threshold and Carbon-Min keep free in every hour for urgent jobs (default 0); a flexible job uses them only if it would otherwise miss its deadline. FIFO, Hourly and Pausable ignore this.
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

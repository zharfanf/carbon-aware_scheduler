# Carbon-aware scheduler

A simulator and scheduler that runs data-centre jobs when and where electricity is cleanest, while still meeting each job's deadline. It is evaluated on a full year of real hourly carbon data, with synthetic jobs and with jobs from a real cluster log.

Gautham Iyer, Dylan Nguyen, Soliyana Shikur, Faishal Zharfan

**Contents**
1. [Summary](#1-summary)
2. [What this project includes](#2-what-this-project-includes)
3. [Method](#3-method)
4. [Results](#4-results)
5. [Limitations](#5-limitations)
6. [Future work](#6-future-work)
7. [Reproducing the results](#7-reproducing-the-results)
8. [References and data sources](#8-references-and-data-sources)

---

## 1. Summary

**Goal.** Reduce the carbon emitted by a cluster's jobs by shifting flexible work to cleaner hours (temporal shifting) or cleaner regions (spatial shifting), without making jobs miss their deadlines.

**Approach.** We simulate a 16-core cluster receiving 100 jobs a day of five types, from urgent web requests to ML training that can wait a day or two. Carbon intensity comes from real hourly data for Germany, France, Great Britain and California (plus Norway and Poland for spatial experiments). Schedulers decide on a *forecast* and are scored on what actually happened. We compare them with FIFO and with the *best possible* schedule, a linear program that knows the future.

**Main findings** (full year 2024, 5 seeds; confirmed on 2023):
- **A naive evaluation overstates savings by 1.7-2.5x.** Dropping missed jobs, UTC arrival times and a perfect forecast all inflate the result.
- **With realistic evaluation, our improved scheduler saves 5-12% of emissions** against FIFO, and misses only 0.3-1.5% of deadlines. The starting design saved 3-11% and missed 2-7%. The improvements are a profile forecast, hour-by-hour re-planning, a learned forecast, and pause and resume.
- **The best possible schedule saves 10-16% with no missed deadlines.** We reach about half of it in Germany and France and 80% in California. Most of the gap is forecast error.
- **Moving jobs between regions saves far more than waiting:** 38% across Germany, France and Great Britain, and up to 49% between Poland and Norway, against 6-8% from time shifting alone. This holds after charging for sending the data. If only half the jobs may change region (e.g. data residency), it still saves 26%.
- **Weather forecasts make the forecast much better where wind and sun drive the grid.** A day ahead they cut its error by a quarter in Germany and Great Britain and add 0.5 and 1.2 points of savings there. They do little in France (nuclear) and nothing in California.
- **Waiting only for a clearly cleaner hour helps.** Starting now unless a later window is at least 5% cleaner keeps the CO2 saved, cuts the average delay by up to 2.3 hours and lowers missed deadlines; with pause and resume, misses fall to 0.0-0.9%. The 5% threshold, chosen on 2024, works as well on 2023. On long real HPC jobs it becomes a trade-off: 0.9 points less CO2 saved for 1 point fewer missed deadlines.
- **Real HPC jobs leave less room for time shifting** (best possible 5-8.5%), but pause and resume matters more for them, because they run for many hours: it adds 2.5-7.0 points to the best possible. This holds on two logs, HPC2N (Sweden) and PIK IPLEX (Germany).

All improvements are statistically significant (paired t-tests, Holm-corrected), though each adds under 1 point on its own.

---

## 2. What this project includes

### Code
| File | Purpose |
|---|---|
| `simulator.py` | The simulation: builds jobs and the carbon timeline, runs every policy on the same inputs, scores emissions and missed deadlines. Command-line entry point. |
| `scheduler.py` | The scheduling policies: FIFO, Threshold, Carbon-Min, Hourly and Pausable. |
| `generate_jobs.py` | Synthetic job generator (five job types, seeded). |
| `learned.py` | The learned forecast (ridge regression per hour ahead, refitted weekly, no look-ahead). |
| `optimal.py` | The best possible schedule: a linear program solved with HiGHS, with and without pausing. |
| `spatial.py` | Several regions, each with its own cluster and jobs; flexible jobs may move, paying for data transfer. |
| `traces.py` | Loader for real job logs in Standard Workload Format (Parallel Workloads Archive). |
| `evaluate.py` | Runs every experiment for the report and writes the tables and figures. |
| `app.py` | Interactive Streamlit demo (section 7.6). |
| `significance.py` | Paired significance tests between configurations. |
| `extra_eval.py` | Block-bootstrap confidence intervals over weekly blocks, paired policy comparisons, monthly and per-job-type breakdowns (by Soliyana Shikur). |
| `reproduce.py` | Re-runs every experiment behind the paper in order, skipping finished steps, then the tests of significance and the figures. |
| `fetch_electricitymaps.py`, `fetch_uk_carbon.py` | Download hourly carbon intensity. |
| `fetch_weather.py` | Downloads archived weather forecasts (wind, sun, temperature) from Open-Meteo for the weather forecast. |
| `tests/` | 210 pytest tests. |

### Data
- Hourly carbon intensity for 2023 and 2024 in `data/`:
  - Electricity Maps: Germany (DE), France (FR), California (US-CAL-CISO), Norway (NO-NO1) and Poland (PL).
  - NESO: Great Britain.
- Archived weather forecasts for each zone, 2023 and 2024, in `data/weather_*.csv` (Open-Meteo, see section 7.2).
- Two cluster logs from the Parallel Workloads Archive, HPC2N and PIK IPLEX (downloaded into `data/traces/`, see section 7.3).

### Results
- `results/eval/` (2024) and `results/eval_2023/` (hold-out year) contain:
  - per-run and summary CSVs for every experiment;
  - the significance tests (`stats_tests.csv`);
  - the figures (`fig_*.png`).

---

## 3. Method

### 3.1 Jobs
Each day, 100 jobs arrive at local hours in the carbon zone's time zone. Each job has a type, a run time, a power draw and a *slack*: how long it may wait and still finish on time. Slack values follow published practice:

| Type | Runtime | Slack | Basis |
|---|---|---|---|
| Web | 2 h | 0 | User-facing; Google's carbon-aware scheduler never shifts these |
| IoT | 1 h | 0-1 h | Real-time data |
| DataAnalytics | 3 h | 6-12 h | Nightly batch work, done by the next morning (Wiesner et al., 2021) |
| Multimedia | 1-2 h | 12-24 h | Delay-tolerant batch work, done within a day (Radovanovic et al., 2021) |
| ML | 3 h | 24-48 h | Training jobs; 24 h is the realistic slack in Sukprasert et al. (2024) |

Jobs with at most 1 h of slack are *urgent*. The rest are *flexible*.

### 3.2 Policies
- **FIFO** (baseline): start as soon as a core is free.
- **Threshold**: start when the forecast carbon is below a cutoff (the 30th percentile of the next 24 h).
- **Carbon-Min**: on arrival, book the cleanest window that still meets the deadline. It can keep cores free for urgent jobs.
- **Hourly**: book nothing on arrival. Every hour, re-plan all waiting jobs on the newest forecast (tightest deadline first, each in its cleanest window), and start those planned for now. An urgent arrival simply displaces a planned job, so no cores need reserving.
- **Pausable**: Hourly, but a flexible job may stop at the end of any hour and resume later, as checkpointing batch jobs can. Each resume costs 6 minutes of extra energy, so a job pauses only when that pays. Urgent jobs never pause.

**Start-now rule** (optional, for Hourly and Pausable): a job that could start now waits only if its best later window is forecast to be at least x% cleaner. Otherwise it starts now (and a Pausable job runs straight through). Small forecast gains are often within the forecast's error, so waiting for them adds delay for little real saving. With x = 0 (the default in every other experiment) the policies always take the cleanest window.

### 3.3 Forecasts
Policies never see the future. They decide on a forecast issued at the time of the decision, and they are scored on the actual carbon intensity.
- **Persistence**: the same hour yesterday.
- **Profile**: the average of each hour over the last 7 days, plus the latest hour's difference from its average, fading by 2% an hour.
- **Learned**: one linear model per hour ahead (up to 60 h). Features are the profile, yesterday's value, the latest anomaly, the 24-hour anomaly and weekends. It is refitted every week on the last 8 weeks.
- **Weather**: the learned forecast plus weather forecasts. For the target hour and for the hour "yesterday's value" comes from, it adds wind power (from the 100 m wind speed, through a simple turbine power curve), sunshine, and heating and cooling demand (degrees below 15 °C and above 22 °C). Each is the average over 4-5 points in the zone's main wind and solar areas.
  - The weather comes from Open-Meteo's archive of past forecasts, not from observed weather. For an hour k hours ahead, the model uses the forecast issued one day before that hour (k ≤ 24), two days before (k ≤ 48) or three days before, so it only sees what was forecast at the time.
  - These day-ahead forecasts are archived from mid-February 2024 for wind and from January 2024 for sun and temperature, except in Great Britain (wind and sun from early March) and Norway (wind from early March). Before that, the latest forecast run is used, which is close to the observed weather and so flatters the forecast. From March on, the two give errors within 0.5 points of each other (section 4.2), so the effect is small; still, the weather simulations start on March 1, 2024.
- **Perfect** and **noisy** (10-30% error): for reference only.

### 3.4 Best possible schedule
`optimal.py` solves a linear program that knows the actual carbon and every job in advance:
- It minimises emissions plus a large penalty per hour late, so it never trades a deadline for carbon.
- Jobs may be split across start times, which makes its emissions a lower bound for any scheduler.
- A second version lets flexible jobs pause, which is the bound for Pausable.

A job may start up to 12 h past its latest on-time start, or as late as FIFO would start it if that is later. The FIFO rule keeps the problem solvable on a congested cluster.

### 3.5 Moving jobs between regions
Each region has its own 16-core cluster and its own jobs. A flexible job may run in another region:
- **Region only:** it runs as soon as it can, in the cleanest region with a free core. It moves only if the other region is cleaner than home over the same hours (transfer included); otherwise it waits at home for a free core, as FIFO would.
- **Region and time:** it moves and also waits for a cleaner hour.

Urgent jobs always stay home, and each region keeps 6 cores free for its own urgent jobs.

Moving has a cost. The job waits for its input data, and sending the data uses 0.01 kWh per GB, charged at the mean carbon intensity of the two regions. Data sizes per core are assumptions:

| Job type | Data per core |
|---|---|
| IoT, Web | 0 GB |
| Multimedia | 1 GB |
| HPC (trace jobs) | 2 GB |
| DataAnalytics | 5 GB |
| ML | 10 GB |

So we test three scenarios:

| Scenario | Delay before a moved job can start | Data sent |
|---|---|---|
| Free | none | none |
| Realistic | 1 h | the sizes above |
| Heavy | 3 h | 5 times the sizes above |

The scheduler weighs the transfer cost against the carbon it saves.

### 3.6 Real job traces
`traces.py` replays real cluster logs: HPC2N, a 240-processor cluster in Sweden (2002-2006), and PIK IPLEX, a 2,560-core climate-research cluster in Germany (2009-2012, replayed from Sep 1, 2009, after its ramp-up months). Their days are mapped onto the carbon year, keeping each job's weekday and hour of day.
- **Run times** are rounded up to whole hours, so each cluster gets 1.5 times its real cores (360 and 3,840). Both then keep about a third of their cores busy.
- **Cores:** each job uses as many cores as it had processors, at 0.1 kW per core.
- **Deadlines:** logs do not record them, so a job may finish up to twice its run time after it arrives (at most 48 h). Alternatively, it gets the time it actually waited in the real queue.

### 3.7 Evaluation setup
- **Period and repeats:** full year 2024 (Jan 2 to Dec 29), with 5 seeds per configuration. The real-job traces use the 4 quarters of the year instead of seeds.
- **Hold-out year:** 2023, which the forecasts were not tuned on.
- **Cluster:** 100 jobs per day on 16 cores.
- **Emissions:** every job runs. A job that misses its deadline runs late and its emissions count, so policies cannot look greener by dropping work.
- **Metrics:** CO2 saved against FIFO on the same jobs and carbon, and the share of jobs that miss their deadline.
- **Significance:** configurations are compared on paired runs (same seed and zone, so the same jobs and carbon). We use a paired t-test with a 95% confidence interval and Holm-correct the p-values for the number of comparisons. Pooling the four zones treats them as independent, which they are not quite, so pooled p-values are indicative.

---

## 4. Results

Each result cell is **CO2 saved vs FIFO / deadlines missed**, as a mean over seeds. Standard deviations are at most 0.2 points for synthetic jobs. FIFO itself misses 1.5%.

### 4.1 From a naive evaluation to the improved scheduler (2024)

| Zone | Naive evaluation | Before improvements | + profile forecast | + hour by hour | + learned forecast | + pause and resume | Best possible |
|---|---|---|---|---|---|---|---|
| Germany | 6.8% / 5.8% | 4.1% / 6.0% | 4.8% / 6.2% | 4.7% / 3.2% | 5.4% / 2.9% | 5.3% / 1.4% | 10.2% / 0% |
| France | 7.4% / 5.5% | 3.0% / 1.7% | 3.8% / 1.5% | 4.9% / 0.9% | 5.6% / 0.8% | 5.5% / 0.3% | 9.8% / 0% |
| Great Britain | 10.2% / 7.3% | 5.7% / 3.6% | 7.6% / 3.2% | 8.9% / 1.8% | 10.2% / 1.5% | 10.3% / 0.5% | 15.7% / 0% |
| California | 18.4% / 5.1% | 10.5% / 7.2% | 10.7% / 7.3% | 11.8% / 3.5% | 11.8% / 3.3% | 11.9% / 1.5% | 14.7% / 0% |

Each column adds one change to the one before:
- "Before improvements" is Carbon-Min deciding on arrival, with yesterday's carbon as the forecast and 6 cores reserved.
- "+ hour by hour" is the Hourly policy with the profile forecast and no reserve.
- "+ learned forecast" swaps the profile forecast for the learned one.
- "+ pause and resume" is Pausable, which pauses 7-12% of jobs.
- "Best possible" may pause jobs. Without pausing it saves only 0.1 points less (10.1, 9.7, 15.6 and 14.6%).

With a perfect forecast, Hourly saves 7.7, 8.8, 13.2 and 12.1%, and Pausable 7.6, 8.4, 13.3 and 12.1%. Figures: `fig_pitfalls.png`, `fig_improve.png`, `fig_headline.png`, `fig_tradeoff.png`.

**Findings**
- **The naive evaluation overstated savings by 1.7-2.5x.** Counting missed jobs as 0 g and using UTC arrival times inflated savings. A midnight cutoff hid some savings, because evening jobs lost their slack.
- **Hour-by-hour scheduling halves missed deadlines without reserved cores.** Because nothing is booked, an urgent arrival displaces a planned job. Reserving cores only hurts it: flexible jobs then wait until their last possible hour.
- **Pause and resume helps deadlines, not carbon.** It leaves CO2 unchanged but cuts missed deadlines by about two thirds (Great Britain: 1.5% to 0.5%). Jobs here run only 1-3 hours, so splitting them gains little carbon, even for the best possible schedule.
- **The best schedule misses no deadlines and saves 10-16%.** The improved scheduler reaches about half of that in Germany and France, two thirds in Great Britain and 80% in California. Most of the gap is forecasting: with a perfect forecast, Hourly gets within 1-3 points of the bound.
- **Slack limits the savings most.** With the same slack for every job and unlimited cores, a perfect forecast saves 19-38% at 24 h and 34-61% at a week. A forecast built from past days cannot use more than about 24 h (`fig_slack.png`).
- **Busy cores leave little room.** Savings fall towards zero and misses rise to 10-23% as utilisation approaches 90% (`fig_load.png`).

### 4.2 Forecasts

Mean absolute error, as a % of each zone's mean (2024):

| Zone | Persistence 6 h | Profile 6 h | Learned 6 h | Weather 6 h | Persistence 24 h | Profile 24 h | Learned 24 h | Weather 24 h | Learned 48 h | Weather 48 h |
|---|---|---|---|---|---|---|---|---|---|---|
| Germany | 21.7 | 12.7 | 12.5 | 11.7 | 21.7 | 20.5 | 20.4 | **15.0** | 25.1 | **16.3** |
| France | 19.6 | 15.9 | 15.6 | 15.6 | 19.5 | 18.9 | 20.4 | 19.6 | 25.6 | 23.3 |
| Great Britain | 32.7 | 18.8 | 18.8 | 16.8 | 32.7 | 30.4 | 30.9 | **22.1** | 35.8 | **25.2** |
| California | 10.6 | 8.6 | 8.2 | 7.9 | 10.6 | 10.3 | 10.2 | 9.5 | 13.2 | 11.7 |

From March 1, using the latest weather run for every hour (as if the weather were known) instead of the run issued the day before changes the error by at most 0.5 points at any horizon (`weather_check.csv`). On 2023, where only the latest run is archived, the weather forecast's error 24 h ahead is 14.4 / 19.7 / 20.0 / 7.5% (DE / FR / GB / CA), against 21.2 / 22.3 / 28.1 / 7.9% for the learned forecast.

Does the better forecast save more carbon? March 1 to December 29, 2024 (each cell is CO2 saved / deadlines missed):

| Zone | Hourly, learned | Hourly, weather | Pausable, learned | Pausable, weather | Hourly, perfect | Pausable, perfect |
|---|---|---|---|---|---|---|
| Germany | 6.0% / 2.9% | 6.5% / 2.9% | 5.9% / 1.4% | 6.4% / 1.4% | 7.9% / 2.9% | 7.8% / 1.4% |
| France | 6.1% / 0.8% | 6.3% / 0.8% | 6.1% / 0.3% | 6.2% / 0.3% | 9.2% / 0.9% | 8.6% / 0.2% |
| Great Britain | 10.4% / 1.7% | 11.6% / 1.7% | 10.6% / 0.6% | 11.8% / 0.6% | 13.4% / 1.8% | 13.4% / 0.7% |
| California | 12.6% / 3.3% | 12.6% / 3.6% | 12.7% / 1.5% | 12.7% / 1.6% | 12.8% / 3.4% | 12.9% / 1.6% |

How many past days the profile averages (error averaged over the four zones, and CO2 saved by Hourly):

| Days averaged | Error 1 h | 6 h | 12 h | 24 h | 24 h, 2023 | Saved DE / FR / GB / CA |
|---|---|---|---|---|---|---|
| 1 (= same as yesterday) | 21.1 | 21.1 | 21.1 | 21.1 | 19.1 | 3.4 / 3.6 / 5.7 / 11.6 |
| 2 | 14.1 | 17.1 | 18.9 | 20.9 | 19.1 | 4.1 / 4.1 / 6.6 / 11.7 |
| 3 | 10.6 | 15.5 | 18.1 | 20.6 | 18.9 | 4.3 / 4.2 / 7.6 / 11.7 |
| 5 | 7.6 | 14.4 | 17.6 | 20.3 | 18.6 | 4.3 / 4.6 / 8.5 / 11.8 |
| 7 (default) | 6.1 | 14.0 | 17.3 | 20.0 | 18.4 | 4.7 / 4.9 / 8.9 / 11.8 |
| 14 | 4.8 | 13.8 | 17.1 | 20.1 | 18.5 | 5.0 / 5.2 / 9.3 / 11.8 |

Figures: `fig_forecast_accuracy.png`, `fig_forecast.png`, `fig_history.png`, `fig_weather.png`.

**Findings**
- **The profile forecast cuts the error 6 h ahead by 20-45%** (by over 40% in Germany and Great Britain) and adds up to 2 points of savings. A day ahead it is only slightly better than persistence. The gain is smallest in California, where yesterday is already a good guess.
- **The learned forecast adds 0.7-1.3 points in Europe** and lowers misses slightly. It is better 1-6 h ahead but no better a day ahead, and it adds nothing in California. The length of its training window (4 weeks to a year) changes the error by under 1 point. Carbon history alone has little more to give.
- **Weather forecasts fix the day-ahead error where wind and sun matter.** A day ahead they cut the error from 20.4% to 15.0% in Germany and from 30.9% to 22.1% in Great Britain, and two days ahead by a third. An hour ahead they change little, because the latest carbon values already show the current weather. France, where nuclear sets most of the carbon, gains under 1 point a day ahead; California, where yesterday is already a good guess, gains little.
- **The better forecast saves more carbon where the error fell.** Weather adds 1.2 points in Great Britain (closing 41% of the gap to a perfect forecast), 0.4-0.5 in Germany (about a quarter of the gap), 0.1-0.2 in France and nothing in California. Missed deadlines are unchanged, and the average delay rises by under 0.1 h (0.3 h in France). France's remaining gap (3 points) is not weather: a perfect forecast still does much better there.
- **Fewer days of history is worse in every zone**, and the error levels off at 7 days. Going to 14 days adds a significant but small 0.25 points.

### 4.3 Start now unless later is clearly cleaner (2024)

Hourly and Pausable with the learned forecast, waiting only for a window forecast to be at least x% cleaner than starting now. x = 0% is the policy as in 4.1. Each cell is CO2 saved / deadlines missed / average delay.

| Zone | Hourly, 0% | Hourly, 5% | Hourly, 10% | Hourly, 20% | Pausable, 0% | Pausable, 5% | Pausable, 10% |
|---|---|---|---|---|---|---|---|
| Germany | 5.4% / 2.9% / 8.3 h | 5.4% / 2.4% / 6.7 h | 4.9% / 1.8% / 5.4 h | 3.9% / 1.2% / 2.9 h | 5.3% / 1.4% / 8.1 h | 5.1% / 0.7% / 6.6 h | 4.6% / 0.3% / 5.3 h |
| France | 5.6% / 0.8% / 5.9 h | 5.7% / 0.6% / 3.6 h | 4.4% / 0.5% / 2.1 h | 2.0% / 0.4% / 0.7 h | 5.5% / 0.3% / 5.7 h | 5.5% / 0.0% / 3.5 h | 4.3% / 0.0% / 2.0 h |
| Great Britain | 10.2% / 1.5% / 6.8 h | 10.3% / 1.1% / 5.2 h | 9.4% / 0.8% / 3.9 h | 6.6% / 0.4% / 2.0 h | 10.3% / 0.5% / 6.1 h | 10.1% / 0.1% / 5.0 h | 9.2% / 0.0% / 3.8 h |
| California | 11.8% / 3.3% / 9.0 h | 12.4% / 2.8% / 8.7 h | 12.7% / 2.8% / 8.4 h | 12.6% / 2.7% / 7.3 h | 11.9% / 1.5% / 8.6 h | 12.3% / 0.9% / 8.5 h | 12.5% / 0.6% / 8.3 h |

A 2% rule is also in `startnow_summary.csv`: it saves 0.1-0.3 points more than 0% in every zone. Figure: `fig_startnow.png`.

**Findings**
- **Waiting for small gains does not pay.** At 5%, Hourly saves as much as at 0% (within 0.05 points) or more, while the average delay falls by 0.3-2.3 hours and missed deadlines fall in every zone. Many of the small gains it waited for were likely forecast error.
- **5% is a good default.** With Pausable it brings missed deadlines down to 0.0-0.9% (from 0.3-1.5%) for at most 0.22 points of CO2 (in Germany), and saves 0.4 points more in California.
- **Above 10% it starts to cost carbon in Europe.** France falls from 5.6% to 2.0% saved at 20%, because its clean hours are often only a little cleaner than now. Deadlines and delay keep improving.
- **California gains from the rule at every level** (11.8% to 12.7% at 10%). A likely reason: its midday solar dip is deep, so the waits that matter are well above 10%, and skipping the small ones leaves free cores for them.

### 4.4 Moving jobs between regions (2024)

Hourly with the profile forecast, 16 cores and 100 jobs per day in each region, realistic transfer costs. "Sending data" is the share of emissions spent on transfers when moving in region and time.

| Regions | Time only | Region only | Region and time | Sending data |
|---|---|---|---|---|
| Europe (DE, FR, GB) | 5.8% / 2.0% | 32.7% / 1.3% | 37.6% / 2.5% | 5.3% |
| All four (+ CA) | 7.5% / 2.4% | 32.2% / 1.4% | 34.6% / 2.8% | 5.2% |
| Europe + Norway, Poland | 4.5% / 2.0% | 41.1% / 1.5% | 46.1% / 2.7% | 6.5% |
| Poland + Norway | 3.6% / 2.0% | 38.6% / 1.0% | 48.5% / 1.8% | 6.3% |

Cost of moving (Europe):

| Transfer cost | Region only | Region and time | Sending data |
|---|---|---|---|
| Free | 24.4% / 0.4% | 38.1% / 1.4% | 0% |
| Realistic | 32.7% / 1.3% | 37.6% / 2.5% | 5.3% |
| Heavy | 26.5% / 2.5% | 27.1% / 4.6% | 20.8% |

Better forecasts and pausing when jobs can move (Europe):

| Setting | Time only | Region and time |
|---|---|---|
| Profile forecast | 5.8% / 2.0% | 37.6% / 2.5% |
| Learned forecast | 6.7% / 1.7% | 38.0% / 2.5% |
| Learned, pausing | 6.6% / 0.7% | 38.4% / 2.7% |
| Perfect forecast | 9.2% / 1.8% | 38.6% / 2.6% |
| Perfect, pausing | 9.1% / 0.7% | 38.8% / 3.1% |

When only some jobs may move (Europe, profile forecast, `movable` experiment). The other flexible jobs are pinned to their home region, as data-residency or licensing rules would require. They can still wait and pause. "Jobs moved" is for region and time.

| Share allowed to move | Region only | Region and time | Jobs moved |
|---|---|---|---|
| 0% (time only) | 5.8% / 2.0% | 5.8% / 2.0% | 0% |
| 25% | 15.1% | 16.6% | 7.7% |
| 50% | 22.9% | 25.6% | 14.7% |
| 75% | 28.9% | 32.5% | 20.4% |
| 100% | 32.7% / 1.3% | 37.6% / 2.5% | 25.0% |

Missed deadlines stay at 1.0-1.3% for region only and 1.7-2.5% for region and time at every share.

Start-now rule and weather forecast when moving (Europe, learned forecast, `spatial_extra` experiment):
- **5% start-now rule, region and time:** +0.96 points of CO2 saved [0.91, 1.02], 0.70 points fewer missed deadlines [-0.78, -0.63], 0.5 h less delay.
- **Weather forecast (from March 1):** +0.62 points for time only, but only +0.10 for region and time.

Figures: `fig_spatial.png`, `fig_movecost.png`, `fig_spatial_improve.png`, `fig_spatial_history.png`.

**Findings**
- **Half the jobs give nearly two thirds of the gain.** If only half of the flexible jobs may change region, region and time still saves 25.6% (against 37.6% with all of them and 5.8% without moving). The gain grows more slowly than the share, because movable jobs compete for the clean region's spare cores. Missed deadlines do not rise.
- **The start-now rule helps more when moving** (+0.96 points, against +0.17 in one region), while the weather forecast barely matters: once jobs can move, the choice of region outweighs the choice of hour.
- **Moving saves far more than waiting.** Running flexible jobs where the grid is cleanest saves 32-41% with almost no delay (under 0.6 h on average). Combined with time shifting it saves 35-38%, against 6-8% from time shifting alone. The limit is the clean region's spare capacity (France).
- **A hydro grid and a coal grid make moving even more valuable.** Adding Norway and Poland raises the saving from 38% to 46%, and Poland with Norway alone reaches 49%.
- **Transfer costs reduce, but do not remove, the gain.**
  - Realistic transfers spend about 5% of emissions on data and cost only 0.5 points against free ones.
  - Heavy transfers (20% of emissions) cut the saving from 38% to 27%.
  - Moving only between regions saves more with realistic costs than with free ones (32.7% vs 24.4%). With free transfers, a job moves only if the clean region has a core free in the very hour it starts. The 1-hour wait for data lets it claim the clean region's cores an hour ahead, so more jobs move (23% of jobs instead of 15%), at the price of more missed deadlines (1.3% vs 0.4%). With heavy transfers, region only (26.5%) nearly matches region and time (27.1%).
  - An earlier version of region only moved a job to any region with a free core, even a dirtier one, just to start it sooner. A full clean region then pushed its own jobs into dirtier grids. With real HPC jobs this emitted up to 17% more than FIFO over a few days. Moving only to a cleaner region fixed it and raised region only from 27% to 33% in Europe; the other modes are unchanged.
- **When jobs can move, the forecast matters little.** Region and time saves 37.5-37.7% whatever the history length (1 to 14 days). The learned forecast and pausing add under 1 point, and a perfect forecast adds only 1. When moving, pausing slightly raises missed deadlines (+0.2 points), because a paused job cannot change region.

### 4.5 Real job traces

The HPC2N log on each zone's carbon data, with 360 cores. Results are means over the 4 quarters of 2024 (standard deviations 0.5-2.8 points).

| Zone | Carbon-Min, yesterday | Hourly, learned | Pausable, learned | Pausable, perfect | Best possible | Best possible, pausing |
|---|---|---|---|---|---|---|
| Germany | 2.5% / 9.9% | 4.6% / 8.5% | 5.6% / 6.1% | 7.8% / 5.7% | 6.1% / 2.9% | 9.2% / 2.8% |
| France | 1.8% / 8.8% | 3.0% / 7.8% | 3.6% / 5.2% | 6.5% / 4.8% | 5.4% / 2.9% | 7.9% / 2.7% |
| Great Britain | 2.7% / 8.7% | 5.7% / 8.0% | 7.2% / 5.4% | 10.4% / 5.6% | 8.5% / 2.9% | 12.0% / 2.8% |
| California | 6.6% / 11.0% | 7.1% / 8.8% | 10.8% / 5.6% | 11.3% / 5.8% | 7.8% / 2.9% | 13.2% / 2.7% |

We also moved the real jobs between Germany, France and Great Britain, with the learned forecast and realistic transfer costs. Each region replays a different week of the log:
- Time shifting alone saves 4.8% / 8.4%.
- Moving in region and time saves 48.0% / 11.8%, or 51.5% / 10.0% with pausing.
- About a quarter of the jobs move, and sending data costs about 2% of emissions.

Figures: `fig_trace.png`, `fig_trace_spatial.png`.

**Findings**
- **Real jobs leave less room for time shifting.** The best possible saves 5-8.5% without pausing, against 10-16% for synthetic jobs. This matches Sukprasert et al. (2024).
- **Every policy misses many deadlines on the real log** (8-11% without pausing), and even the best possible misses 2.9%. The cluster is busy and run times are rounded up to whole hours, so some jobs cannot finish on time in any schedule.
- **Pausing matters for real jobs.** HPC jobs run for many hours, so the best possible gains 2.5-5.4 points from pausing (0.1 for synthetic jobs). Pausable beats Hourly by 1.7 points and cuts misses by 2.7 points, pausing 17-20% of the jobs. In California it beats even the best possible schedule without pausing.
- **Moving between regions dominates here too**, saving 45-48%. Unlike with synthetic jobs, it raises missed deadlines by about 3 points, because the many-core jobs moved to France fill its spare cores.

**How much the deadline assumption matters** (`trace_stretch`, HPC2N, Pausable with the learned forecast). Logs do not record deadlines, so each job must finish within a multiple of its run time; 2x is the default above.

| Deadline | Germany | France | Great Britain | California | Mean |
|---|---|---|---|---|---|
| 1.5x run time | 2.6% / 10.7% | 2.0% / 9.9% | 4.1% / 9.9% | 5.0% / 9.7% | 3.4% / 10.0% |
| 2x (default) | 5.6% / 6.1% | 3.6% / 5.2% | 7.2% / 5.4% | 10.8% / 5.6% | 6.8% / 5.6% |
| 3x | 8.9% / 4.0% | 5.6% / 3.0% | 11.1% / 3.1% | 16.6% / 3.2% | 10.5% / 3.3% |
| 4x | 10.0% / 3.0% | 6.5% / 1.9% | 12.8% / 2.1% | 18.3% / 2.5% | 11.9% / 2.4% |

**Start-now rule and weather forecast on real jobs** (`trace_extra`, HPC2N, Pausable, learned forecast):

| Zone | 0% (default) | 5% start-now rule | Weather forecast |
|---|---|---|---|
| Germany | 5.6% / 6.1% | 4.4% / 4.6% | 6.3% / 6.1% |
| France | 3.6% / 5.2% | 2.5% / 4.0% | 3.9% / 5.8% |
| Great Britain | 7.2% / 5.4% | 6.1% / 4.6% | 8.1% / 5.5% |
| California | 10.8% / 5.6% | 10.6% / 5.0% | 10.8% / 5.6% |

- **Savings scale with the assumed deadlines** (3.4% at 1.5x to 11.9% at 4x), so the 2x results are a reference point, not a prediction.
- **The weather forecast helps real jobs too:** +0.49 points [0.26, 0.71] with no change in misses, or +0.46 [0.19, 0.74] without the first quarter, which has no archived day-ahead weather.
- **The 5% start-now rule is a trade-off on real jobs.** It costs 0.93 points of CO2 [-1.23, -0.63] but cuts misses by 1.03 points and delay by 0.56 h. Real jobs run for many hours, so a 5% cleaner window is worth more in absolute terms than for short synthetic jobs. Treat the threshold as a knob between carbon and deadlines.
- These two experiments were run on HPC2N only. The PIK runs were stopped: each PIK simulation takes hours, and HPC2N already answers the question.

**Second log: PIK IPLEX** (`python evaluate.py --trace pik`, results in `results/eval_pik/`). The same experiments with 3,840 cores, about 600 jobs a day (standard deviations 0.3-3.8 points):

| Zone | Carbon-Min, yesterday | Hourly, learned | Pausable, learned | Pausable, perfect | Best possible | Best possible, pausing |
|---|---|---|---|---|---|---|
| Germany | 1.9% / 4.4% | 4.1% / 3.2% | 6.4% / 2.2% | 8.7% / 2.9% | 5.8% / 0.5% | 9.1% / 0.4% |
| France | 1.3% / 3.7% | 2.9% / 2.8% | 4.6% / 1.7% | 7.9% / 2.4% | 5.2% / 0.5% | 8.4% / 0.4% |
| Great Britain | 1.7% / 3.8% | 5.3% / 3.2% | 9.0% / 1.9% | 12.5% / 2.4% | 8.2% / 0.5% | 13.0% / 0.4% |
| California | 3.8% / 4.7% | 4.5% / 2.5% | 10.4% / 2.9% | 11.1% / 2.7% | 5.2% / 0.5% | 12.2% / 0.4% |

Moving the jobs between Germany, France and Great Britain: time shifting alone saves 4.2% / 2.8% (6.6% / 2.0% with pausing); region and time saves 55.0% / 4.9% (56.2% / 3.1% with pausing), moving 13.5% of the jobs.

- **The findings hold on a second log.** The order of the policies is the same. Pausing adds 2.5-7.0 points to the best possible across both logs (3.2-7.0 on PIK), and Pausable with the learned forecast beats the best possible without pausing in Germany, Great Britain and California (only California on HPC2N).
- **Pausing matters even more on PIK.** Pausable beats Hourly by 3.4 points [2.3, 4.5], more than a perfect forecast adds (2.4 points).
- **PIK misses far fewer deadlines** (2-3% for the online policies, 0.5% for the best possible), because it is less congested than HPC2N.
- **"Slack = real wait" does not transfer.** PIK jobs waited little in the real queue, so with that slack Pausable saves only 0.6-1.7%. Results that use the real wait depend on how busy the original machine was.

### 4.6 Hold-out year (2023)

All results were re-run on 2023, which the forecasts were not tuned on (`results/eval_2023/`). Values are given for DE / FR / GB / CA:
- The starting design saves 3.3 / 2.4 / 4.6 / 6.8%, missing 4-7% of deadlines.
- The improved scheduler (learned forecast, pause and resume) saves 4.8 / 4.7 / 7.8 / 7.4%, missing 0.7-1.6%.
- The best possible saves 9.3 / 9.4 / 13.4 / 9.8%.
- On the real job traces, the improved scheduler saves 4.1-6.7% and the best possible 5.1-7.5% (8.4-10.3% with pausing). Moving in region and time saves 44.6%, or 47.0% with pausing.

Every significant 2024 gain holds in 2023, with the same sign. Two small effects also become significant in 2023:
- Pausing costs 0.08-0.11 points of CO2, while still cutting misses by 1.3 points.
- The profile forecast raises Carbon-Min's misses by 0.17 points.

**Start-now rule and weather forecast on 2023.** Both were added after the 2024 results, so 2023 also checks that they are not tuned to 2024:
- **Start-now rule, 5% (Hourly):** saves 4.7 / 4.8 / 8.4 / 8.1% against 4.9 / 4.8 / 7.8 / 7.5% at 0%, and misses 1.1-2.7% instead of 1.7-3.4%. Pooled paired changes: CO2 saved +0.25 points [0.07, 0.43], misses -0.54 [-0.61, -0.48], start delay -1.46 h [-1.75, -1.18]. In 2024 they were +0.17, -0.43 and -1.43 h, so the 5% threshold chosen on 2024 holds on 2023.
- **Weather forecast (Mar 1 to Dec 29, Hourly):** saves 6.0 / 6.4 / 9.2 / 7.6% against 5.6 / 6.0 / 8.1 / 7.6% with the learned forecast; perfect saves 7.5 / 8.6 / 10.8 / 7.9%. Pooled: +0.51 points [0.30, 0.72] (2024: +0.47), with misses +0.12 points [0.04, 0.20].
- **Caveat:** for 2023 the weather archive holds only the latest forecast run, so the weather forecast there uses near-observed weather at every hour ahead. That makes the 2023 weather result optimistic: it confirms the direction of the gain, not its size.

Figure: `fig_holdout.png`.

### 4.7 Statistical significance

Results are paired differences in percentage points (hours for delay), with 95% confidence intervals. Significance marks use Holm-adjusted p-values: * p < 0.05, ** p < 0.01, *** p < 0.001. The correction covers all comparisons of a metric, the trace, start-now and weather ones included.

The synthetic-job comparisons are pooled over the four zones (20 pairs). The moving comparisons are in Europe (5 pairs).

| Comparison (2024) | CO2 saved | Missed deadlines |
|---|---|---|
| profile vs yesterday forecast (Carbon-Min) | +0.89 [0.58, 1.21] *** | -0.04 [-0.16, 0.08] |
| hour by hour vs on arrival (profile) | +0.84 [0.58, 1.10] *** | -2.22 [-2.81, -1.62] *** |
| learned vs profile forecast (Hourly) | +0.69 [0.47, 0.90] *** | -0.22 [-0.29, -0.16] *** |
| pause and resume vs not (learned) | -0.01 [-0.07, 0.05] | -1.23 [-1.47, -0.99] *** |
| pause and resume vs not (perfect) | -0.11 [-0.22, -0.00] | -1.28 [-1.50, -1.06] *** |
| best possible vs Pausable, learned (gap left) | +4.39 [3.92, 4.85] *** | -0.91 [-1.16, -0.65] *** |
| best possible with vs without pausing | +0.11 [0.10, 0.12] *** | 0 |
| 7 vs 1 days of history (Hourly) | +1.50 [0.97, 2.02] *** | +0.20 [0.09, 0.31] * |
| 14 vs 7 days of history (Hourly) | +0.25 [0.19, 0.32] *** | -0.03 [-0.08, 0.02] |
| moving: region and time vs time only | +31.8 [31.7, 32.0] *** | +0.55 [0.44, 0.66] ** |
| moving: realistic vs free transfers | -0.53 [-0.62, -0.44] ** | +1.09 [1.00, 1.20] *** |
| moving: heavy vs realistic transfers | -10.5 [-10.6, -10.5] *** | +2.04 [1.97, 2.10] *** |
| moving: learned vs profile forecast | +0.44 [0.39, 0.49] *** | -0.07 [-0.14, 0.01] |
| moving: pausing vs not (learned) | +0.38 [0.35, 0.41] *** | +0.20 [0.16, 0.25] * |

The trace comparisons are pooled over 16 pairs (4 zones x 4 quarters), and the moving comparison over 4 pairs:

| Comparison (2024) | CO2 saved | Missed deadlines |
|---|---|---|
| Pausable vs Hourly (learned) | +1.71 [0.87, 2.54] ** | -2.72 [-3.21, -2.23] *** |
| Hourly, learned vs Carbon-Min, yesterday | +1.71 [1.15, 2.26] *** | -1.31 [-1.88, -0.74] ** |
| best possible with vs without pausing | +3.63 [2.77, 4.48] *** | -0.12 [-0.24, -0.01] |
| moving: region and time vs time only | +43.2 [35.6, 50.8] * | +3.39 [1.63, 5.15] |

The start-now rule and the weather forecast, pooled over the four zones (20 pairs):

| Comparison (2024) | CO2 saved | Missed deadlines | Average delay (h) |
|---|---|---|---|
| start now unless 5% cleaner vs always wait (Hourly) | +0.17 [0.05, 0.29] * | -0.43 [-0.49, -0.38] *** | -1.43 [-1.79, -1.07] *** |
| start now unless 10% cleaner vs always wait (Hourly) | -0.40 [-0.78, -0.02] | -0.67 [-0.82, -0.52] *** | -2.54 [-3.12, -1.96] *** |
| start now unless 10% cleaner vs always wait (Pausable) | -0.59 [-0.95, -0.24] * | -0.67 [-0.83, -0.52] *** | -2.27 [-2.86, -1.67] *** |
| weather vs learned forecast (Hourly, from March 1) | +0.47 [0.26, 0.69] ** | +0.04 [-0.04, 0.13] | +0.09 [0.02, 0.16] * |
| weather vs learned forecast (Pausable, from March 1) | +0.45 [0.20, 0.69] ** | +0.00 [-0.03, 0.04] | +0.10 [0.02, 0.17] |

What the tests show:
- Every improvement to the forecast or the scheduler is significant, though each adds under 1 point.
- Pause and resume does not change the CO2 saved for synthetic jobs, but cuts missed deadlines by 1.2 points.
- The improved scheduler is still 4.4 points short of the best possible.
- A 5% start-now rule is significantly better on all three metrics. At 10% the delay and misses keep falling but the CO2 saved drops (significant per zone in Europe, while California gains).
- The weather forecast's gain is significant pooled and in Germany, France and Great Britain; in California it is -0.06 points with Pausable (significant but negligible).
- With only 4 quarters, most per-zone trace differences are not significant.
- Some per-zone results differ in sign from the pooled ones. For example, pausing saves slightly less carbon in Germany and France and slightly more in Great Britain and California.

Per-zone results are in `results/eval/stats_tests.csv` and `results/eval_2023/stats_tests.csv`.

**Block bootstrap** (`extra_eval.py`, by Soliyana Shikur; results in `results/extra_learned/`). The tests above vary only the workload seed, not the grid. Resampling whole weeks (2,000 resamples, seeds pooled within a week) also captures week-to-week changes in the grid:
- Pausable with the learned forecast saves 4.3-6.3% in Germany, 4.7-6.4% in France, 9.1-11.5% in Great Britain and 10.8-13.0% in California (95% intervals). That is about +-1 point, ten times wider than the spread across seeds.
- Paired differences stay narrow, because both policies see the same weeks. Pausing changes CO2 saved by -0.16 [-0.22, -0.10] in Germany, -0.10 [-0.20, -0.00] in France, +0.11 [-0.00, +0.23] in Great Britain and +0.10 [0.03, 0.17] in California, and cuts misses by 0.5-1.8 points everywhere. The near-zero pooled effect hides small effects of opposite sign.

**Policy comparison with block-bootstrap intervals** (`extra_eval.py`, by Soliyana Shikur; results in `results/extra/`).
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

**Who saves the carbon (by job type).** DataAnalytics, Multimedia and ML are 59-64% of FIFO emissions and carry nearly all of the savings; IoT saves under 1.2% and Web is flat or negative. So about 40% of emissions cannot be shifted. Web jobs (no slack) miss 4-21% of deadlines under Carbon-Min and 2-10% under Hourly, because flexible jobs crowd into the clean hours. Under Hourly, ML jobs save less than under Carbon-Min and are slightly worse than FIFO in Germany (-2.2%) and California (-3.9%), while DataAnalytics provides 89% and 93% of the saving there. This is not yet explained (see Future work).


---

## 5. Limitations

- **Average, not marginal, carbon.** We use the average carbon intensity of the grid. The emissions actually caused by extra load (marginal intensity) can differ, so these savings are estimates for this model.
- **Synthetic jobs and assumed parameters.** These assumptions all affect the size of the savings:
  - the job mix, run times and slack of the synthetic jobs (based on published practice);
  - the data sizes per job type;
  - the 6-minute resume cost;
  - power that is constant per job.
- **Trace replay.** Rounding run times up to whole hours makes the real logs busier than they were. Deadlines are invented, because logs do not record them. Both logs (HPC2N, PIK IPLEX) are from scientific clusters and more than a decade old; cloud or machine-learning workloads may behave differently.
- **Which jobs may move.** In the `movable` experiment the pinned jobs are chosen at random. Real residency rules pin particular workloads (for example, large or sensitive data), which may change the result.
- **The bound on busy clusters.** On the real log, the best possible schedule lets a job start as late as FIFO would when no on-time start exists. It is still a valid lower bound on emissions for that lateness, but it misses some deadlines (2.9%).
- **Statistics.** Pooled tests treat zones as independent, although they share the same jobs. Trace results rest on only 4 quarters.
- **Forecast inputs.** The weather forecast uses 4-5 points per zone and a generic turbine power curve, not the actual plant locations and capacities. Before March 2024 (and for all of 2023) its weather inputs come from the latest forecast run, which is closer to the observed weather than a real forecast. It has not been tried with real jobs or when moving jobs between regions.
- **Start-now rule.** The 5% value was chosen on 2024. It holds on 2023 (section 4.6) and when moving jobs, but on long real jobs it trades carbon for deadlines (section 4.5).

---

## 6. Future work

- Explain why Hourly saves less than FIFO on ML jobs in Germany and California (see the per-job-type results in 4.7): planning tightest deadlines first may leave ML jobs the dirtier windows.
- Stop flexible jobs from crowding out urgent ones: Web jobs (no slack) miss 2-10% of deadlines under Hourly. Record FIFO's per-type miss rate as a baseline.
- Add a random-deferral baseline and sweep the Threshold percentile (fixed at 30).
- Give job types different power draws (for example GPU-heavy ML jobs).
- Model inter-region communication overhead using each job's input size and the bandwidth available on the link. Account for concurrent transfers, then measure how the resulting delays affect emissions savings and missed deadlines.
- Use marginal carbon intensity where it is available.
- Run sensitivity sweeps over the assumed parameters (data sizes, resume cost, slack).

---

## 7. Reproducing the results

### 7.1 Setup
``pip install -r requirements.txt``

This installs time zone data (needed on Windows), matplotlib for figures, scipy for the best-possible bound and pytest for the tests. `requirements-lock.txt` pins the exact versions used for the paper (Python 3.13).

**Everything at once:** ``python reproduce.py`` runs every experiment behind the paper and report in order, then the significance tests and figures (about a day on 16 cores; `--workers 8` uses less memory, `--dry-run` lists the steps and which are done). Each step is skipped when its results exist, so it can be stopped and restarted. It downloads the PIK IPLEX log on first use; everything else is in `data/`. `CITATION.cff` gives the citation.

### 7.2 Carbon data
**Electricity Maps** (DE, FR, US-CAL-CISO, NO-NO1, PL):
1. Get an API key from the [Electricity Maps portal](https://portal.electricitymaps.com).
2. Create a `.env` file in this folder containing `ELECTRICITYMAPS_API_KEY=your-key` (git ignores it).
3. Run `python fetch_electricitymaps.py DE 2024` to download a full year to `data/em_DE_2024_hourly.csv`. Your plan must include past data. Without a year, the script adds the last 24 hours to `data/em_DE_hourly.csv`.

**Great Britain** (NESO, no key): ``python fetch_uk_carbon.py 2024``

This downloads NESO's [Historic GB Generation Mix](https://www.neso.energy/data-portal/historic-generation-mix) and writes `data/uk_2024_hourly.csv` (hourly gCO2/kWh, UTC). Several years can be given at once.

**Weather forecasts** (Open-Meteo, no key): ``python fetch_weather.py`` writes `data/weather_<ZONE>_<year>.csv` for every zone in 2023 and 2024 (or `--zones DE GB --years 2024`). It takes a few minutes per file. Only the `weather` forecast needs these files.

The scored days need complete carbon data. In zones east of UTC, the first local day of a file starts before the data does, so start from the second day.

### 7.3 Real job traces
The loader reads the Standard Workload Format (SWF) used by the [Parallel Workloads Archive](https://www.cs.huji.ac.il/labs/parallel/workload/logs.html). The tested log is HPC2N Seth: a 240-processor Linux cluster in Sweden, July 2002 to January 2006, with 202,871 jobs in the cleaned version. Download it into `data/traces/`:

``curl -L -o data/traces/HPC2N-2002-2.2-cln.swf.gz https://www.cs.huji.ac.il/labs/parallel/workload/l_hpc2n/HPC2N-2002-2.2-cln.swf.gz``

The second log is PIK IPLEX: a 2,560-core cluster at the Potsdam Institute for Climate Impact Research, April 2009 to July 2012, with 742,964 jobs (717,573 that ran). There is no cleaned version. It ramps up slowly (816 jobs in May 2009) and has a 23-day gap in January 2011, so the evaluation starts its replay on Sep 1, 2009 (`TRACES` in `evaluate.py`). Download it (10 MB):

``curl -L -o data/traces/PIK-IPLEX-2009-1.swf.gz https://www.cs.huji.ac.il/labs/parallel/workload/l_pik_iplex/PIK-IPLEX-2009-1.swf.gz``

Run its experiments with `python evaluate.py --trace pik --only trace trace_bound trace_spatial` (written to `results/eval_pik/`). They take several hours; the simulations need about 0.4 GB per worker and the best possible schedule several GB, so run the bound on one worker.

How a log is replayed (`traces.py`):
- **Dates.** Trace day k becomes simulated day k, starting on the same weekday. Each job keeps its local hour of day, moved to the carbon zone's time zone.
- **Whole hours.** A job arrives in the hour it was submitted and runs for its run time rounded up, so a 3-minute job holds its processors for a full hour. Use more `--cores` than the real machine to offset this.
- **Cores and power.** A job uses as many cores as it had processors (at most `--cores`) and draws 0.1 kW per core. Savings in % do not depend on the power.
- **Slack.** `--trace-slack stretch` (default) lets a job finish up to `--trace-stretch` (default 2) times its run time after it arrives, at most 48 h later. `--trace-slack wait` gives each job the time it actually waited in the queue.
- **Bounds and moving between regions.** Trace jobs work in both versions of the best possible schedule and in `spatial.py`. A moved trace job sends 2 GB per core (assumed). When several regions replay the same log, give each a different `trace_skip_days` so they get different weeks.

Other logs in the archive use the same format and should load the same way; HPC2N and PIK IPLEX have been tested.

### Regional hardware sensitivity

```sh
python heterogeneity.py --days 7 --seeds 42 43 44 --out /tmp/heterogeneity.csv
```

The experiment compares local FIFO, earliest-finish routing, and carbon-aware
routing in Germany and France. Both routing policies use the same hourly
planner, transfer delay, and guest capacity reserve. Earliest-finish picks the
placement that completes soonest and prefers home on a tie. Carbon-aware
routing uses forecast compute and transfer emissions to rank placements.

The three scenarios use reference hardware in both regions, faster hardware in
Germany, and faster hardware in France. The last two swap the same machines.
Workloads, deadlines, grid data, and hardware assignments are shared by all
policies within each scenario. The CSV reports modeled emissions, savings
against that scenario's local FIFO, and deadline misses overall and by job
origin. Compare absolute emissions across hardware scenarios because each has
its own FIFO emissions.

The fast profile defaults to half the runtime and 1.5 times active power.
Change these assumptions with `--fast-runtime` and `--fast-power`, and vary
capacity with `--fast-cores`. Each job keeps its core demand and original
deadline. Scaled runtimes are rounded up to whole hours, which can hide speedups
for short jobs. These profiles are sensitivity assumptions. To replay HPC2N,
pass `--trace data/traces/HPC2N-2002-2.2-cln.swf.gz`. Both regions must be able
to fit their home trace jobs in all three scenarios.

### 7.4 Running the evaluation
``python evaluate.py``

This runs every experiment over the four zones for the full year with 5 seeds. It uses all CPU cores, prints the tables, and writes CSVs and figures to `results/eval/`. Each experiment changes one thing from the base setup, which is the design before the improvements: 100 jobs per day, 16 cores, 6 reserved, realistic slack, persistence forecast, Threshold and Carbon-Min.

| Experiment | What changes | Figure |
|---|---|---|
| `pitfalls` | naive evaluation (UTC arrivals, perfect forecast, slack ending at midnight, missed jobs dropped), fixed one step at a time | `fig_pitfalls.png` |
| `reserve` | 0 to 10 reserved cores: savings against missed deadlines | `fig_reserve.png` |
| `slack` | the same slack for every job, 0 h to a week, with 1000 cores (perfect and persistence forecasts) | `fig_slack.png` |
| `forecast` | perfect, noisy (10/20/30% error), profile, learned and persistence forecasts | `fig_forecast.png` |
| `load` | 50 to 175 jobs per day, Carbon-Min and Hourly | `fig_load.png` |
| `improve` | profile and learned forecasts, hour-by-hour scheduling and pause and resume, alone and together (Hourly and Pausable reserve no cores) | `fig_improve.png` |
| `accuracy` | no simulation: forecast error by hours ahead, persistence vs profile vs learned vs weather; also, from March 1, the weather forecast with day-ahead vs latest weather runs (`weather_check.csv`) | `fig_forecast_accuracy.png` |
| `history` | how many past days the profile forecast averages (1 to 14): forecast error and the Hourly policy's savings | `fig_history.png` |
| `bound` | the best possible schedule, with and without pausing (a few minutes per solve) | added to `fig_improve.png` |
| `spatial` | moving flexible jobs between regions with realistic transfer costs: Europe, all four, Europe with Norway and Poland, Poland with Norway | `fig_spatial.png` |
| `movecost` | moving jobs in Europe with free, realistic and heavy transfer costs | `fig_movecost.png` |
| `spatial_improve` | moving jobs in Europe with the profile, learned and perfect forecasts, with and without pause and resume | `fig_spatial_improve.png` |
| `spatial_history` | moving jobs in Europe, profile forecast averaging 1 to 14 days | `fig_spatial_history.png` |
| `trace` | real jobs (HPC2N log, 360 cores; or `--trace pik`: PIK IPLEX, 3,840 cores, into `results/eval_pik`): the policies and forecasts of `improve`, and slack = the real queue wait | `fig_trace.png` |
| `trace_bound` | the best possible schedule for the real jobs, with and without pausing | added to `fig_trace.png` |
| `trace_spatial` | moving the real jobs between Germany, France and Great Britain (each replays a different week), with and without pausing | `fig_trace_spatial.png` |
| `weather` | Hourly and Pausable with the learned and weather forecasts (and perfect, for reference), March 1 to Dec 29 | `fig_weather.png` |
| `startnow` | the start-now rule: Hourly and Pausable (learned forecast) wait only for a window at least 0, 2, 5, 10 or 20% cleaner | `fig_startnow.png` |
| `movable` | moving jobs in Europe when only 0, 25, 50, 75 or 100% of flexible jobs may change region (the rest are pinned, e.g. by data residency) | - |
| `spatial_extra` | moving jobs in Europe with the start-now rule (5%), and with the weather forecast from March 1 | - |
| `trace_stretch` | real jobs with deadlines at 1.5, 3 and 4 times their run time (2 is in `trace`), Pausable with the learned forecast | - |
| `trace_extra` | real jobs with the start-now rule (5%) and the weather forecast, Pausable | - |
| `stats` | no simulation: paired significance tests from the saved runs (also `python significance.py [folder]`) | `stats_tests.csv` |
| `summary` | figures only: the whole story per zone, savings against misses, 2023 vs 2024 | `fig_headline.png`, `fig_tradeoff.png`, `fig_holdout.png` |
| `timeline` | figure only: two days in California, when each policy runs jobs | `fig_timeline.png` |

The trace experiments split the year into 4 quarters instead of seeds, each replaying a different part of the log. `fig_daily_profile.png` shows the average daily carbon curve in each zone. Error bars and `_sd` columns are the standard deviation over seeds, or over quarters for the trace experiments.

Useful options:
- `--quick`: 4 weeks and 2 seeds, a few minutes.
- `--only pitfalls reserve`: run only the named experiments.
- `--seeds N`: number of seeds.
- `--plot-only`: redraw the figures from the saved CSVs.
- `--year 2023`: use another year of data; results go to `results/eval_2023/`.

**Extra analysis (`extra_eval.py`).** Runs the simulator directly and writes `results/extra/`:

`python extra_eval.py --policies Threshold Carbon-Min Hourly` (full year, 3 seeds; add `--quick` for 28 days, `--threshold-sweep` for a Threshold percentile sweep; Pausable is slow, so leave it out for quick looks)

| Output | Content |
|---|---|
| `headline.csv` | Saving vs FIFO with a 95% block-bootstrap interval (weekly blocks), missed deadlines, mean and p95 delay, grams saved per extra hour of delay, grid variability |
| `paired.csv` | Policy-vs-policy differences in saving and missed deadlines with paired block-bootstrap intervals |
| `monthly.csv` | Saving by month and zone |
| `by_type.csv` | Saving, share of emissions and missed deadlines per job type |

The intervals for the paper's main configuration (learned forecast, Hourly and Pausable, 5 seeds) are in `results/extra_learned/`:
`python extra_eval.py --forecast learned --policies Hourly Pausable --seeds 5 --zones DE --out results/extra_learned/DE` (repeat per zone).

### 7.5 Running a single simulation
``python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01 --days 7``

This scores 7 days starting 2024-06-01 with 100 jobs arriving per day. Without `--carbon`, a built-in synthetic curve is used: ``python simulator.py 20``.

With real jobs:

``python simulator.py 1 --trace data/traces/HPC2N-2002-2.2-cln.swf.gz --carbon data/em_DE_2024_hourly.csv --day 2024-03-04 --days 28 --cores 240 --forecast profile``

How the simulation works:
- **Continuous days.** All days share one hourly timeline, so jobs and deadlines can run past midnight. One warm-up day is simulated first; its jobs occupy cores but are not scored.
- **Local time.** Jobs arrive at local hours in the carbon zone's time zone. The zone is taken from the file name for DE, FR, US-CAL-CISO, NO-NO1, PL and the UK; otherwise pass `--tz`. Carbon data is in UTC.
- **Forecasts.** Policies decide using a forecast issued when each job arrives (for Hourly and Pausable, issued every hour). Emissions are scored with the actual values.
- **Every job runs.** A job that cannot meet its deadline counts as a miss and runs late, in the first slot left free by the on-time jobs.

Options:
- `NUM_JOBS`: jobs arriving each day.
- `--carbon CSV` and `--day YYYY-MM-DD`: carbon file and first scored day (local time).
- `--days N`: consecutive days to score (default 1).
- `--warmup N`: unscored days simulated first (default 1).
- `--tz ZONE`: time zone of job arrivals, e.g. `Europe/Berlin`.
- `--forecast persistence|profile|learned|weather|perfect|noisy`: what the policies see (default `persistence`). `weather` needs the zone's weather file (section 7.2). `--forecast-error 0.1` sets the relative error for `noisy`.
- `--policies P ...`: policies to compare with FIFO (default `Threshold Carbon-Min Hourly Pausable`).
- `--trace SWF`, `--trace-slack stretch|wait`, `--trace-stretch X`: real jobs from a Parallel Workloads Archive log. `NUM_JOBS` and `--slack` are then ignored.
- `--slack tight|realistic|HOURS`: how long jobs may wait (default `tight`, the original values), or the same number of hours for every job.
- `--cores N`: cores available each hour. Synthetic jobs use one core each; trace jobs use their processor count.
- `--reserve R`: cores that Threshold and Carbon-Min keep free in every hour for urgent jobs (default 0). A flexible job uses them only if it would otherwise miss its deadline. FIFO, Hourly and Pausable ignore this.
- `--urgent-slack U`: jobs with at most U hours of slack count as urgent (default 1).
- `--min-gain X`: the start-now rule for Hourly and Pausable. A job that could start now waits only if a later window is forecast to be at least X cleaner, e.g. `0.05` (default 0).
- `--seed N`: random seed (default 42). Each day's jobs depend only on the seed and the day's position.
- `--arrival-model diurnal|poisson`: class-specific arrivals (default) or a homogeneous Poisson process conditioned on the daily job count.
- `--threshold X`: Threshold cutoff in gCO2/kWh.
- `--threshold-pct P`: Threshold cutoff as the P-th percentile of the forecast for the next 24 h (default 30 with real data).
- `--drop-misses`, `--midnight-cutoff`: bring back the naive behaviour, for comparison only. Missed jobs never run and count as 0 g, and slack ends at local midnight.
- `--out PATH`: per-job results CSV (default `results.csv`). Times are hours since local midnight of the first scored day.

The `tight` slack profile (the original values) gives Web 0-1 h, IoT 1 h, DataAnalytics 0-2 h, Multimedia 4 h and ML 4 h. The `realistic` profile is the table in section 3.1.

To compare arrival models with the same job count, seed, capacity, and carbon trace:

```sh
python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01 --out diurnal.csv
python simulator.py 100 --cores 16 --carbon data/em_DE_2024_hourly.csv --day 2024-06-01 --arrival-model poisson --out poisson.csv
```

### 7.6 Interactive demo
``streamlit run app.py``

This opens a browser page with three tabs:
- **One region:** pick a zone, dates, workload (synthetic, or the HPC2N or PIK IPLEX log if downloaded), forecast (including weather, if its files are downloaded), cores and the start-now rule (which also applies to region-and-time moves in the second tab). The tab shows:
  - each policy's CO₂ saved and missed deadlines, and the best possible schedule;
  - when FIFO and a chosen policy run the work, against the carbon curve;
  - savings by job type;
  - a download of the per-job results.
- **Move between regions:** choose a region set, the transfer cost, whether jobs may pause and what share of flexible jobs may change region (the rest are pinned to their home region, as data-residency rules can require), and see time-only, region-only and region-and-time results next to each region's carbon curve.
- **Report figures:** the full-year figures from `results/eval/` and `results/eval_pik/`.

Runs of up to a week take a few seconds (longer with the PIK log, about 600 jobs a day), and results are cached.

### 7.7 Tests
``python -m pytest``

The 210 tests in `tests/` cover:
- **policies:** the cleanest window, deadlines, reserved cores, and never using more cores than exist;
- **job generator:** fixed output for a fixed seed, and slack ranges;
- **forecasts:** none looks at the future, and the profile is exact for a repeating day;
- **hour-by-hour scheduling:** urgent arrivals displace planned jobs, and with plentiful cores it matches Carbon-Min;
- **pause and resume:** the cleanest hours, the resume overhead, and urgent jobs never pause;
- **the bounds:** including a congested queue;
- **moving costs:** they lower the saving, and prohibitive costs keep jobs home;
- **learned forecast:** no look-ahead, and it learns a weekly pattern;
- **weather forecast:** it learns carbon from the wind, uses only the weather run issued ahead (falling back to the latest run where that is missing), never sees future carbon, and finds its weather file;
- **start-now rule:** a job waits only for a clearly cleaner window, and starts at the first free hour otherwise;
- **trace loading:** SWF parsing, weekday and hour mapping, rounding, and slack rules;
- **significance tests;**
- **multi-core jobs, time zones and daylight saving, and whole simulation runs.**

---

## 8. References and data sources

- Philipp Wiesner, Ilja Behnke, Dominik Scheinert, Kordian Gontarska and Lauritz Thamsen. "Let's Wait Awhile: How Temporal Workload Shifting Can Reduce Carbon Emissions in the Cloud". *Middleware 2021*.
- Ana Radovanovic et al. "Carbon-Aware Computing for Datacenters". Google, 2021.
- Thanathorn Sukprasert, Abel Souza, Noman Bashir, David Irwin and Prashant Shenoy. "On the Limitations of Carbon-Aware Temporal and Spatial Workload Shifting in the Cloud". *EuroSys 2024*.
- Dror G. Feitelson, Dan Tsafrir and David Krakov. "Experience with using the Parallel Workloads Archive". *Journal of Parallel and Distributed Computing* 74(10), pp. 2967-2982, October 2014. [Archive](https://www.cs.huji.ac.il/labs/parallel/workload/)
- The HPC2N workload log was graciously provided by Ake Sandgren (HPC2N, Umeå University); Michael Jack is credited with getting it to the archive. [Log page](https://www.cs.huji.ac.il/labs/parallel/workload/l_hpc2n/index.html)
- The workload log from the PIK IPLEX was graciously provided by Ciaron Linstead (Potsdam Institute for Climate Impact Research). [Log page](https://www.cs.huji.ac.il/labs/parallel/workload/l_pik_iplex/index.html)
- Carbon intensity data: [Electricity Maps](https://www.electricitymaps.com) and NESO's [Historic GB Generation Mix](https://www.neso.energy/data-portal/historic-generation-mix).
- Weather forecasts: [Open-Meteo](https://open-meteo.com) Previous Runs API (archived forecasts, CC BY 4.0).

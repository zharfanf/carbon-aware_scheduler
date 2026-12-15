"""
Interactive demo of the carbon-aware scheduler.

    streamlit run app.py

Pick a grid zone, some days and a workload; the app runs every policy on the
same jobs and carbon data and shows what each saves, which deadlines it
misses, and when it runs the work. A second tab moves jobs between regions.
"""
import os
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from evaluate import REGION_SETS, TRACE_REGION_OFFSET, TRACES, ZONE_TZ, ZONES
from simulator import POLICIES, Config, simulate, summarize, weather_file

# ------------------------------------------------------------------ styling
# Reference dataviz palette: categorical hues in fixed order, text in inks.
POLICY_COLOURS = {"Threshold": "#257de0", "Carbon-Min": "#f47230",
                  "Hourly": "#00b894", "Pausable": "#f2a600"}
REGION_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
URGENT, FLEXIBLE = "#9c9c9c", "#6a4ce2"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
URGENT_TYPES = {"Web", "IoT"}
POLICY_NOTES = {
    "FIFO": "Starts each job as soon as a core is free (the baseline).",
    "Threshold": "Starts a job when the forecast is below the 30th percentile of the next 24 h.",
    "Carbon-Min": "Books the cleanest window before the deadline when the job arrives.",
    "Hourly": "Re-plans all waiting jobs every hour on the newest forecast.",
    "Pausable": "Hourly, but flexible jobs may pause and resume (6 min of energy per resume).",
}
FORECAST_NOTES = {
    "persistence": "same hour yesterday",
    "profile": "average of the last 7 days, corrected by the latest hour",
    "learned": "linear model refitted weekly (needs 2 weeks of history)",
    "weather": "learned, plus wind, sun and temperature forecasts",
    "perfect": "knows the future (reference only)",
}
MODE_NAMES = {"home": "Time only", "space": "Region only", "both": "Region and time"}
# Real job logs (evaluate.TRACES): label, and the cores slider (min, max, step).
TRACE_CHOICES = {
    "hpc2n": ("Real HPC log: HPC2N (Sweden, 240 processors)", (240, 600, 20),
              "The real machine had 240 processors; run times are rounded up to hours, so 360 offsets that."),
    "pik": ("Real HPC log: PIK IPLEX (Germany, 2,560 cores)", (2560, 5120, 128),
            "The real machine had 2,560 cores; run times are rounded up to hours, so 3,840 offsets that. "
            "About 600 jobs a day, so it runs slower than HPC2N."),
}

st.set_page_config(page_title="Carbon-aware scheduler", layout="wide")


def style(fig, height):
    fig.update_layout(
        template="simple_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
        font=dict(color=INK, size=13), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    font=dict(color=MUTED)),
        bargap=0.1)
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont=dict(color=MUTED))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, gridwidth=1, linecolor=AXIS,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12))
    return fig


# --------------------------------------------------------------- simulation
def zone_file(zone, year):
    return ZONES[zone][1].format(year=year)


def available(zone, year):
    return os.path.exists(zone_file(zone, year))


def make_config(zone, year, start, days, jobs, cores, slack, forecast, seed, trace,
                reserve, min_gain=0.0):
    """trace: "" for synthetic jobs, else a key of evaluate.TRACES."""
    cfg = Config(num_jobs=jobs, carbon=zone_file(zone, year), day=start, days=days,
                 cores=cores, slack=slack, forecast=forecast, seed=seed,
                 tz=ZONE_TZ[zone], reserve=reserve, min_gain=min_gain)
    if trace:
        path, _, _, skip = TRACES[trace]
        cfg = replace(cfg, num_jobs=1, trace=path,
                      trace_skip_days=skip + (start - date(year, 1, 1)).days)
    return cfg


@st.cache_data(show_spinner=False, max_entries=32)
def run_region(params, best):
    cfg = make_config(*params)
    rows, info = simulate(cfg)
    bound = None
    if best:
        from optimal import bound_summary
        bound = bound_summary(cfg, pausable=True)
    return rows, info, bound


@st.cache_data(show_spinner=False, max_entries=16)
def run_regions(params, region_set, cost, pausable, movable=1.0):
    from spatial import MOVE_COSTS, run_spatial
    zone, year, *rest = params
    cfgs = []
    for i, z in enumerate(REGION_SETS[region_set]):
        cfg = replace(make_config(z, year, *rest), movable=movable)
        if cfg.trace:   # each region replays a different week of the log
            cfg = replace(cfg, trace_skip_days=cfg.trace_skip_days + TRACE_REGION_OFFSET * i)
        cfgs.append(cfg)
    return run_spatial(cfgs, cost=MOVE_COSTS[cost], pausable=pausable)


@st.cache_data(show_spinner=False, max_entries=16)
def carbon_series(zone, year, start, hours):
    """Actual carbon intensity for `hours` from local midnight of `start`."""
    from simulator import read_carbon_csv
    by_hour = read_carbon_csv(zone_file(zone, year))
    t0 = datetime.combine(start, time(), ZoneInfo(ZONE_TZ[zone])).astimezone(timezone.utc)
    return [by_hour.get(t0 + timedelta(hours=h)) for h in range(hours)]


def local_times(start, tz, hours):
    t0 = datetime.combine(start, time(), ZoneInfo(tz)).astimezone(timezone.utc)
    return [(t0 + timedelta(hours=h)).astimezone(ZoneInfo(tz)).replace(tzinfo=None)
            for h in range(hours)]


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Settings")
zone_names = {z: ZONES[z][0] for z in ZONES}
zone = st.sidebar.selectbox("Grid zone", list(ZONES), format_func=zone_names.get)
years = [y for y in (2024, 2023) if available(zone, y)]
if not years:
    st.error(f"No carbon data for {zone_names[zone]} in data/. See README, section 7.2.")
    st.stop()
year = st.sidebar.selectbox("Year", years)
start = st.sidebar.date_input("First day", date(year, 3, 4),
                              min_value=date(year, 1, 16), max_value=date(year, 12, 15))
days = st.sidebar.slider("Days", 1, 14, 3)

logs = [k for k in TRACE_CHOICES if os.path.exists(TRACES[k][0])]
trace = st.sidebar.radio("Jobs", [""] + logs, index=0,
                         format_func=lambda k: TRACE_CHOICES[k][0] if k else "Synthetic",
                         help=None if len(logs) == len(TRACE_CHOICES) else
                         "Download the other job logs first (README, section 7.3).")
use_trace = bool(trace)
if use_trace:
    jobs, slack = 1, "realistic"
    lo, hi, step = TRACE_CHOICES[trace][1]
    cores = st.sidebar.slider("Cores", lo, hi, TRACES[trace][1], step,
                              help=TRACE_CHOICES[trace][2])
else:
    jobs = st.sidebar.slider("Jobs per day", 25, 200, 100, 5)
    cores = st.sidebar.slider("Cores", 4, 64, 16)
    slack = st.sidebar.radio("Slack", ["realistic", "tight"], horizontal=True,
                             help="realistic: ML may wait 24-48 h, analytics 6-12 h, web jobs not at all.")
has_weather = all(os.path.exists(weather_file(zone_file(z, year)))
                  for z in ZONES if available(z, year))
forecasts = [f for f in FORECAST_NOTES if f != "weather" or has_weather]
forecast = st.sidebar.selectbox("Forecast the policies see", forecasts, index=2,
                                format_func=lambda f: f"{f}: {FORECAST_NOTES[f]}",
                                help=None if has_weather else
                                "Run python fetch_weather.py to add the weather forecast.")
min_gain = st.sidebar.slider("Start now unless later is at least this much cleaner (%)",
                             0, 20, 0,
                             help="The start-now rule, for Hourly, Pausable and 'Region and time' "
                                  "when moving jobs. 0 always takes the cleanest window; "
                                  "5-10% skips small gains that are within the forecast's error.")
reserve = st.sidebar.slider("Cores Threshold and Carbon-Min keep free for urgent jobs", 0,
                            min(10, cores - 1), 0 if use_trace else min(6, cores - 1),
                            help="Without a reserve they fill the cluster and urgent jobs miss deadlines. "
                                 "Hourly and Pausable never need one.")
seed = st.sidebar.number_input("Seed", 0, 10_000, 42)
params = (zone, year, start, days, jobs, cores, slack, forecast, int(seed), trace, reserve,
          min_gain / 100)

st.title("Carbon-aware scheduler")
st.caption("Runs data-centre jobs when and where electricity is cleanest, without missing deadlines. "
           "Every policy runs on the same jobs and carbon data; it decides on a forecast and is scored on what actually happened.")

tab_region, tab_move, tab_report = st.tabs(["One region", "Move between regions", "Report figures"])

# ----------------------------------------------------------------- tab 1
with tab_region:
    best = st.checkbox("Also compute the best possible schedule (knows the future; a few seconds)",
                       value=days <= 7)
    with st.spinner("Simulating ..."):
        try:
            rows, info, bound = run_region(params, best)
        except Exception as e:      # e.g. dates outside the carbon data
            st.error(f"Could not run: {e}")
            st.stop()
    summary = summarize(rows)
    policies = [p for p in POLICIES if p != "FIFO" and p in summary]

    # Headline numbers
    cols = st.columns(len(policies) + (1 if bound else 0))
    for col, p in zip(cols, policies):
        s = summary[p]
        col.metric(p, f"{s['saving_pct']:.1f}% CO₂ saved", help=POLICY_NOTES[p])
        col.caption(f"{s['miss_pct']:.1f}% deadlines missed · {s['avg_delay']:.1f} h avg wait"
                    + (f" · {s['paused_pct']:.0f}% paused" if p == "Pausable" else ""))
    if bound:
        cols[-1].metric("Best possible", f"{bound['saving_pct']:.1f}% CO₂ saved",
                        help="Linear program that knows the actual carbon and every job in advance, and may pause jobs.")
        cols[-1].caption(f"{bound['miss_pct']:.1f}% deadlines missed")
    fifo = summary["FIFO"]
    st.caption(f"Against FIFO on the same {fifo['n']} jobs: {fifo['emissions'] / 1000:.1f} kg CO₂, "
               f"{fifo['miss_pct']:.1f}% deadlines missed. Data: {info['source']}, times in {info['tz']}.")

    # When the work runs
    st.markdown("**When the work runs**")
    inspect = st.radio("Show when the work runs for", policies, index=policies.index("Hourly")
                       if "Hourly" in policies else 0, horizontal=True)
    runs, job_cores = info["runs"], info["cores"]
    types = {r["job_id"]: r["type"] for r in rows if r["policy"] == "FIFO"}
    last = max((h for p in ("FIFO", inspect) for hs in runs[p].values() for h in hs), default=0)
    hours = min(max(days * 24, last + 1), days * 24 + 48)
    x = local_times(start, info["tz"], hours)
    carbon = info["carbon"][:hours]

    def load(policy):
        urgent, flexible = [0] * hours, [0] * hours
        for jid, hs in runs[policy].items():
            target = urgent if types[jid] in URGENT_TYPES else flexible
            for h in hs:
                if 0 <= h < hours:
                    target[h] += job_cores[jid]
        return urgent, flexible

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=[0.36, 0.32, 0.32],
                        subplot_titles=("Carbon intensity (actual)", "FIFO: cores in use",
                                        f"{inspect}: cores in use"))
    fig.add_trace(go.Scatter(x=x, y=carbon, name="gCO₂/kWh", line=dict(color=INK, width=2),
                             showlegend=False, hovertemplate="%{y:.0f} gCO₂/kWh"), row=1, col=1)
    for row, policy in ((2, "FIFO"), (3, inspect)):
        urgent, flexible = load(policy)
        for name, ys, colour in (("Urgent jobs (web, IoT)", urgent, URGENT),
                                 ("Flexible jobs", flexible, FLEXIBLE)):
            fig.add_trace(go.Bar(x=x, y=ys, name=name, marker=dict(color=colour, line=dict(width=0)),
                                 legendgroup=name, showlegend=row == 2,
                                 hovertemplate=f"{name}: %{{y}} cores<extra>{policy}</extra>"),
                          row=row, col=1)
        fig.add_hline(y=cores, line=dict(color=MUTED, width=1, dash="dot"), row=row, col=1)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="gCO₂/kWh", row=1, col=1)
    fig.update_yaxes(title_text="cores", row=2, col=1)
    fig.update_yaxes(title_text="cores", row=3, col=1)
    for a in fig.layout.annotations:
        a.update(font=dict(size=13, color=INK), x=0, xanchor="left")
    st.plotly_chart(style(fig, 620), width="stretch")
    st.caption("The dotted line is the cluster's capacity. Carbon-aware policies move flexible work "
               "(purple) out of the dirty hours; urgent work (grey) runs on arrival under every policy.")

    # Savings by job type
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**CO₂ saved by job type**: the savings come from the flexible jobs")
        fig = go.Figure()
        type_order = [t for t in ("Web", "IoT", "Multimedia", "DataAnalytics", "ML", "HPC")
                      if t in fifo["by_type"]]
        for p in policies:
            ys = []
            for t in type_order:
                base = fifo["by_type"][t]["emissions"]
                ys.append(100 * (1 - summary[p]["by_type"][t]["emissions"] / base) if base else 0)
            fig.add_trace(go.Bar(x=type_order, y=ys, name=p, marker=dict(
                color=POLICY_COLOURS[p], cornerradius=4, line=dict(width=0)),
                hovertemplate=f"{p}: %{{y:.1f}}%<extra></extra>"))
        fig.update_layout(barmode="group", hovermode="x")
        fig.update_yaxes(title_text="CO₂ saved vs FIFO (%)")
        fig.add_hline(y=0, line=dict(color=AXIS, width=1))
        st.plotly_chart(style(fig, 360), width="stretch")
    with right:
        table = pd.DataFrame([{
            "Policy": p,
            "CO₂ (kg)": round(summary[p]["emissions"] / 1000, 1),
            "Saved vs FIFO (%)": round(summary[p]["saving_pct"], 1),
            "Missed (%)": round(summary[p]["miss_pct"], 1),
            "Avg wait (h)": round(summary[p]["avg_delay"], 1),
        } for p in ["FIFO"] + policies])
        st.markdown("**All policies**")
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download per-job results (CSV)",
                           pd.DataFrame(rows).to_csv(index=False).encode(),
                           file_name=f"schedule_{zone}_{start}.csv", mime="text/csv")

    with st.expander("How the policies work"):
        for p, note in POLICY_NOTES.items():
            st.markdown(f"- **{p}**: {note}")
        st.markdown("Jobs that miss their deadline still run (late), and their emissions count.")

# ----------------------------------------------------------------- tab 2
with tab_move:
    st.markdown("Each region has its own cluster and jobs. Flexible jobs may run in another region; "
                "urgent ones stay home. A moved job waits for its data, and sending the data uses energy.")
    c1, c2, c3 = st.columns(3)
    usable = [n for n, zs in REGION_SETS.items() if all(available(z, year) for z in zs)]
    region_set = c1.selectbox("Regions", usable,
                              format_func=lambda n: f"{n} ({', '.join(ZONES[z][0] for z in REGION_SETS[n])})")
    cost = c2.selectbox("Transfer cost", ["realistic", "free", "heavy"],
                        format_func={"free": "Free", "realistic": "Realistic (1 h wait, 1-10 GB)",
                                     "heavy": "Heavy (3 h wait, 5x the data)"}.get)
    pausable = c3.checkbox("Allow pause and resume")
    movable = st.slider("Flexible jobs allowed to change region (%)", 0, 100, 100, 25,
                        help="The rest are pinned to their home region, as data-residency rules "
                             "can require; they still wait for cleaner hours.")
    with st.spinner("Simulating every region ..."):
        try:
            moved = run_regions(params, region_set, cost, pausable, movable / 100)
        except Exception as e:
            st.error(f"Could not run: {e}")
            st.stop()

    cols = st.columns(3)
    for col, mode in zip(cols, ("home", "space", "both")):
        if mode not in moved:
            continue
        m = moved[mode]
        col.metric(MODE_NAMES[mode], f"{m['saving_pct']:.1f}% CO₂ saved")
        extra = ""
        if mode != "home":
            extra = f" · {m.get('moved_pct', 0):.0f}% of jobs moved · {m.get('transfer_pct', 0):.1f}% of CO₂ on data"
        col.caption(f"{m['miss_pct']:.1f}% deadlines missed{extra}")

    zones = REGION_SETS[region_set]
    hours = days * 24
    st.markdown("**Carbon intensity in each region**")
    fig = go.Figure()
    for i, z in enumerate(zones):
        fig.add_trace(go.Scatter(
            x=local_times(start, ZONE_TZ[z], hours), y=carbon_series(z, year, start, hours),
            name=ZONES[z][0],
            line=dict(color=REGION_COLOURS[i], width=2),
            hovertemplate=f"{ZONES[z][0]}: %{{y:.0f}}<extra></extra>"))
    fig.update_yaxes(title_text="gCO₂/kWh", rangemode="tozero")
    st.plotly_chart(style(fig, 380), width="stretch")
    st.caption("Times are each region's local time. The gap between regions is usually far larger "
               "than the swing within a day, which is why moving work saves more than waiting.")

# ----------------------------------------------------------------- tab 3
with tab_report:
    st.markdown("Full-year results from `python evaluate.py` (2024, 5 seeds). See the README for the full report.")
    figs = [("eval", "fig_headline.png", "From a naive evaluation to the improved scheduler, per zone"),
            ("eval", "fig_spatial.png", "Moving jobs between regions"),
            ("eval", "fig_startnow.png", "Starting now unless later is clearly cleaner"),
            ("eval", "fig_forecast_accuracy.png", "Forecast error by hours ahead"),
            ("eval", "fig_weather.png", "Adding weather forecasts (March to December)"),
            ("eval", "fig_trace.png", "Real jobs from the HPC2N log"),
            ("eval_pik", "fig_trace.png", "Real jobs from the PIK IPLEX log")]
    shown = False
    for folder, name, caption in figs:
        path = os.path.join("results", folder, name)
        if os.path.exists(path):
            st.subheader(caption)
            st.image(path, width="stretch")
            shown = True
    if not shown:
        st.info("No figures yet: run `python evaluate.py` first.")

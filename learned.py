# learned.py
"""
A learned carbon-intensity forecast: one linear model for each number of
hours ahead (1 .. LEADS), fitted by ridge regression.

For a forecast issued at hour i (hours before i are observed) of hour
h = i - 1 + k, k hours after the latest observation, the features are:

  profile    the 7-day mean of the same hour of day (the profile forecast)
  yesterday  the same hour on the latest observed day (persistence)
  anomaly    the latest hour's difference from its own profile value
  anomaly24  that difference averaged over the latest 24 hours
  weekend    whether hour h, and the day `yesterday` comes from, fall on a
             weekend (demand, and so carbon, is lower then)

With `weather` (the weather forecast), four more features for hour h and
for the hour `yesterday` comes from: wind power, sunshine, and heating and
cooling demand from temperature (degrees below 15 C and above 22 C). For
hour h they come from the weather forecast issued as many days ahead as
k: the run a day before for k <= 24, two days before for k <= 48, three
days before beyond. Where that run is not archived (`lead_matched=False`,
or missing data), the latest run is used, which is closer to the observed
weather than a real forecast would be. The `yesterday` hour is in the past,
so it uses the latest run.

Each model is refitted every REFIT_HOURS on the WINDOW_DAYS before the refit
hour, using only forecasts whose target hour was already observed then, so
the forecast never sees the future. Until there are MIN_DAYS of data it has
no fit (NaN), and the simulator falls back to the profile forecast.
"""
import numpy as np

LEADS = 60              # hours ahead modelled (slack is at most 48 h)
REFIT_HOURS = 24 * 7
WINDOW_DAYS = 56
MIN_DAYS = 14
RIDGE = 1.0


WEATHER_DAYS = 4        # runs 0 (latest) .. 3 days before the hour
HEAT_BELOW, COOL_ABOVE = 15.0, 22.0


def weather_features(weather, run):
    """(n, 4) features from the weather forecast `run` days before: wind,
    solar, heating and cooling degrees. `weather` maps wind, solar and temp
    to (WEATHER_DAYS, n) arrays, NaN where a run is missing."""
    t = weather["temp"][run]
    return np.column_stack([weather["wind"][run], weather["solar"][run] / 1000,
                            np.maximum(0, HEAT_BELOW - t) / 10,
                            np.maximum(0, t - COOL_ABOVE) / 10])


def learned_forecasts(actual, profile, weekend=None, weather=None, lead_matched=True):
    """Returns a (LEADS, len(actual)) array: [k - 1][i] is the forecast,
    issued at hour i, of hour i - 1 + k; NaN where there is no fit yet.
    `weather` (optional) adds weather-forecast features, as described above."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(profile, dtype=float)
    n = len(a)
    w = np.zeros(n) if weekend is None else np.asarray(weekend, dtype=float)
    anom = a - p
    cum = np.concatenate([[0.0], np.cumsum(anom)])
    out = np.full((LEADS, n), np.nan)
    issued = np.arange(1, n)                       # forecasts need one observation
    last = issued - 1
    lo24 = np.maximum(0, issued - 24)
    anom24 = (cum[issued] - cum[lo24]) / (issued - lo24)
    if weather is not None:
        latest = weather_features(weather, 0)
        runs = [latest] + [np.where(np.isnan(f), latest, f) for f in
                           (weather_features(weather, d) for d in range(1, WEATHER_DAYS))]

    for k in range(1, LEADS + 1):
        h = last + k
        ok = h < n
        back = 24 * ((k - 1) // 24 + 1)            # same hour, latest observed day
        lo = h - back
        ok &= lo >= 0
        i, hh, ll = issued[ok], h[ok], lo[ok]
        x = np.column_stack([np.ones(len(i)), p[ll], a[ll], anom[i - 1],
                             anom24[ok], w[hh], w[ll]])
        if weather is not None:
            run = min((k - 1) // 24 + 1, WEATHER_DAYS - 1) if lead_matched else 0
            x = np.column_stack([x, runs[run][hh], latest[ll]])
        y = a[hh]
        penalty = RIDGE * np.eye(x.shape[1])
        penalty[0, 0] = 0.0
        for start in range(24 * MIN_DAYS, n, REFIT_HOURS):
            train = (hh < start) & (hh >= start - 24 * WINDOW_DAYS)
            if train.sum() < 24 * 7:
                continue
            xt, yt = x[train], y[train]
            beta = np.linalg.solve(xt.T @ xt + penalty, xt.T @ yt)
            use = (i >= start) & (i < start + REFIT_HOURS)
            out[k - 1, i[use]] = np.maximum(0.0, x[use] @ beta)
    return out

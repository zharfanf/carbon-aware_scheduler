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


def learned_forecasts(actual, profile, weekend=None):
    """Returns a (LEADS, len(actual)) array: [k - 1][i] is the forecast,
    issued at hour i, of hour i - 1 + k; NaN where there is no fit yet."""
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

    for k in range(1, LEADS + 1):
        h = last + k
        ok = h < n
        back = 24 * ((k - 1) // 24 + 1)            # same hour, latest observed day
        lo = h - back
        ok &= lo >= 0
        i, hh, ll = issued[ok], h[ok], lo[ok]
        x = np.column_stack([np.ones(len(i)), p[ll], a[ll], anom[i - 1],
                             anom24[ok], w[hh], w[ll]])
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

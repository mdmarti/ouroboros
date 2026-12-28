"""
How the syllables of one juvenile zebra finch (org545) change over weeks of learning (plan item B1, Fig 4 A-C).

    python -m analysis_scripts.juvenile_learning analyze --data-dir FOLDER_WITH_PKLS --save-dir NEW_FOLDER

Input: syl_<syllable>_omegas_gammas_5ms_smooth.pkl for each syllable: 'omega' and 'gamma', one array (renditions x time, in
order of time) per day, and 'days' (YYYYMMDD). No model or GPU is needed.

    embed    omega and gamma of all renditions from the audio (GPU), in order of time, from onset to offset. Use this rather than the
             files made by the notebook: in those, renditions are as long as the longest one in the recording, so that shorter ones
             include what comes after them  -> SAVE/syl_*.pkl; then `analyze --data-dir SAVE`
    verify   recomputes one day from the audio (GPU) and compares it to the saved file: are the values those of this model, are
             renditions in order of time, and which hours of the day do they cover?      -> SAVE/verify_<syllable>_<day>.json
    analyze  the four analyses below, for all syllables                                   -> SAVE/*.csv, *.svg

    predictability   does one day tell what happens on the next? (see 5.)          -> SAVE/predictability.csv, .svg

All are about whole trajectories: omega and gamma at 100 times from onset to offset, each latent divided by its SD across
renditions of a day (one number per syllable). There is one test per syllable; results per time point are corrected for all
time points and both latents. p values per syllable are also given corrected (Holm) for the number of syllables.

Noise
-----
The independent unit is the day: songs differ from day to day for reasons other than learning, and neighbouring days are
alike. Noise is what is left of the daily means after a smooth curve (natural spline, `df`) is fit at every time point. All p
values are from simulated noise with the same covariance across the trajectory, and a correlation between days (`rho`) that is
estimated from it, both corrected for the part of the noise that the curve takes up. Slow drift that lasts more than several
days cannot be told from learning.
With df = 5 the curve cannot follow large changes within less than about a week. They then count as noise: `rho` is high, and
effects are missed rather than made up. If there is a warning about this, compare --df 7 and 9 (more false positives if days
really are that alike).

1. Onset: when does each part start to change? (moving average)
    EWMA control chart. The exponential moving average over renditions starts at the mean of the first `n_baseline` days and is
    read at the end of each later day. Onset is the first of `run` days in a row outside the limits, on the same side. Limits:
    exceeded anywhere in 5% of simulations without learning. The average lags behind the song, so the order of onsets
    means more than their dates.
2. Is learning linear? (daily means)
    trajectory(time, day) = a(time) + b(time) * day, compared to the smooth curve at every time point; summed over the
    trajectory. `linear_share`: the part of the smooth change that the lines explain, corrected for noise.
3. Does it turn back? (daily means)
    D1 = middle - early and D2 = late - middle, for three equally spaced periods of `n_period` days.
    continuation = D1.D2 / D1.D1, over the whole trajectory: 1 is linear, 0 levels off, -1 returns completely. The noise of
    the middle period is in both and would look like a return; its expected contribution is subtracted. p_return is against
    levelling off, the closest case without a return. Not computed if D1 is no larger than noise.
4. Within a day, and overnight (first and last `n` renditions, as in muscimol_analysis.py)
    within = last - first of a day; overnight = first of a day - last of the day before.
    progress: the part along the direction of learning around that day (mean of 2-4 days later minus 2-4 days earlier, so none of
    the songs it is applied to), tested against 0 across days.
    night_continuation: as in 3, with D1 within a day and D2 the night after: 0 the night keeps the change, -1 undoes it.
    A daily rhythm (e.g. warming up every morning) also gives -1, but no progress.
    This needs first and last renditions that are from the morning and evening: see the warning about capped days, and `verify`.

5. Can one day be predicted from the days before? (`predictability`)
    daily pattern   change within a day (last - first `n`). `similarity` between days 1, 2, ... apart: correlation of the patterns,
                    corrected for noise (1: the same every day). Alike at all distances means a daily rhythm; alike only for
                    neighbouring days means learning that carries on. p: against patterns of random sign
    direction       change over `g` days up to yesterday, vs change over the `g` days from today on. They have no day in common,
                    since the noise of a shared day would make them opposite. p: against days in random order
    skill           how much smaller (squared) errors are when tomorrow is predicted from the last k days, compared to predicting no
                    change (for the daily pattern: compared to no pattern). 0 or less: no use. The size of the predicted change is
                    fitted on the other days. `possible`: skill of a perfect prediction, which cannot predict noise (daily pattern only)
    jump            difference between consecutive days at the same time of day, as in muscimol_analysis.py: how much it varies from
                    one day to the next without any manipulation

Duration and loudness are not in the saved files, so changes in them are not controlled for.
"""

import datetime
import glob
import json
import os
import pickle
import re

import fire
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import spearmanr

from analysis_scripts.common import embed_vocalizations, format_axis, load_best_model, plt, resolve_model_path
from analysis_scripts.marmoset_decoding import holm
from analysis_scripts.muscimol_analysis import _Mean, _size, sign_flip
from data.load_data import _read_wav, _to_float

N_POINTS = 100
LATENTS = ("omega", "gamma")
OMEGA, GAMMA, INK, GRID = "#2a78d6", "#1baf7a", "#52514e", "#a3a29c"
FILE = "syl_{}_omegas_gammas_5ms_smooth.pkl"


# ---- data


def _shrink(x):
    """renditions x time -> renditions x N_POINTS"""
    n = x.shape[1]
    if n % N_POINTS == 0:
        return x.reshape(len(x), N_POINTS, -1).mean(2)
    old, new = np.linspace(0, 1, n), np.linspace(0, 1, N_POINTS)
    return np.stack([np.interp(new, old, row) for row in x])


def _read(path, hatch_date):
    """ages (dph), and a list of arrays (renditions x latents x time), one for each day"""
    with open(path, "rb") as f:
        d = pickle.load(f)
    assert len(d["omega"]) == len(d["gamma"]) == len(d["days"]), f"{path}: {len(d['omega'])} arrays for {len(d['days'])} days"
    hatched = datetime.datetime.strptime(str(hatch_date), "%Y%m%d")
    ages = np.array([(datetime.datetime.strptime(str(day), "%Y%m%d") - hatched).days for day in d["days"]])
    X = [np.stack([_shrink(np.asarray(o, float)), _shrink(np.asarray(g, float))], 1) for o, g in zip(d["omega"], d["gamma"])]
    X = [x[np.isfinite(x).all((1, 2))] for x in X]
    order = np.argsort(ages)
    return ages[order], [X[i] for i in order]


# ---- daily means and their noise


def _spline_basis(x, df):
    """natural cubic spline with `df` columns, the first two of which are 1 and x"""
    x = (x - x.min()) / (x.max() - x.min())
    k = np.quantile(x, np.linspace(0, 1, df))
    d = [(np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[-1], 0) ** 3) / (k[-1] - k[j]) for j in range(df - 1)]
    return np.column_stack([np.ones_like(x), x, *(d[j] - d[-1] for j in range(df - 2))])


def _hat(A):
    q, _ = np.linalg.qr(A)
    return q @ q.T


class _Days:
    """daily means (days x points; omega and gamma one after the other), their fits, and simulated noise"""

    def __init__(self, ages, means, df, n_sim, rng):
        self.ages, self.m, self.df, self.n = ages, means, df, len(ages)
        assert self.n > 2 * df, f"{self.n} days are too few"
        self.line, self.smooth = _hat(np.column_stack([np.ones(self.n), ages])), _hat(_spline_basis(ages, df))
        residual = means - self.smooth @ means
        self.rho = self._correlation(residual)
        days = self._covariance(self.rho)
        # the curve also takes up part of the noise: what is left has this much of its variance, summed over days
        kept = np.trace(days - self.smooth @ days)
        self.sd = np.sqrt((residual**2).sum(0) / kept) + 1e-12
        u, size, time = np.linalg.svd(residual, full_matrices=False)
        time = (size[:, None] * time / np.sqrt(kept))[size > 1e-9 * size[0]]  # time.T @ time: covariance across the trajectory
        self.noise = np.linalg.cholesky(days) @ rng.standard_normal((n_sim, self.n, len(time))) @ time
        # each simulation is compared to its own estimate of the noise, as the data are
        self.sd0 = np.sqrt(((self.noise - self.smooth @ self.noise) ** 2).sum(1) / kept) + 1e-12

    def _covariance(self, rho):
        return rho ** np.abs(self.ages[:, None] - self.ages).astype(float)

    def _correlation(self, residual):
        """correlation of the noise of consecutive days: the one that gives the residuals the correlation they have"""
        next_day = np.triu(np.abs(self.ages[:, None] - self.ages) == 1)
        observed = ((residual @ residual.T) * next_day).sum() / (residual**2).sum()
        left = np.eye(self.n) - self.smooth
        grid = np.linspace(0, 0.95, 96)
        expected = [(k * next_day).sum() / np.trace(k) for k in (left @ self._covariance(r) @ left for r in grid)]
        return float(grid[np.argmin(np.abs(np.array(expected) - observed))])

    def _squares(self, m):
        """what is explained by the lines and by the smooth curve, and what is left: sums over days"""
        center = m.mean(-2, keepdims=True)
        line, smooth = self.line @ m, self.smooth @ m
        return ((line - center) ** 2).sum(-2), ((smooth - center) ** 2).sum(-2), ((m - smooth) ** 2).sum(-2)


def _p(null, observed):
    """share of simulations (first axis) at least as large as observed"""
    return (1 + (null >= observed - 1e-12).sum(0)) / (1 + len(null))


def linearity(days):
    """see 2. at the top"""
    fitted = days.line @ days.m
    line, smooth, left = days._squares(days.m)
    line0, smooth0, left0 = days._squares(fitted + days.noise)
    f, f0 = (smooth - line) / left, (smooth0 - line0) / left0
    whole, whole0 = (smooth - line).sum() / left.sum(), (smooth0 - line0).sum(1) / left0.sum(1)
    noise_line, noise_smooth, noise_left = days._squares(days.noise)
    share = (line.sum() - noise_line.sum(1).mean()) / (smooth.sum() - noise_smooth.sum(1).mean())
    t, t0 = np.sqrt(line / left), np.sqrt(noise_line / noise_left)
    slope = (fitted[-1] - fitted[0]) / (days.ages[-1] - days.ages[0])
    null_slope = ((days.line @ days.noise)[:, -1] - (days.line @ days.noise)[:, 0]) / (days.ages[-1] - days.ages[0])
    return ({"p_not_linear": float(_p(whole0, whole)), "linear_share": float(np.clip(share, 0, 1))},
            {"slope_per_day": slope, "slope_se": null_slope.std(0), "slope_p": _p(t0.max(1)[:, None], t[None]),
             "not_linear_p": _p(f0.max(1)[:, None], f[None])})


def _periods(ages, n):
    """indices of the first n, last n, and the n days closest to the middle between them"""
    early, late = np.arange(n), np.arange(len(ages) - n, len(ages))
    center = (ages[early].mean() + ages[late].mean()) / 2
    middle = np.sort(np.argsort(np.abs(ages - center), kind="stable")[:n])
    assert middle[0] > early[-1] and middle[-1] < late[0], "periods overlap: use a smaller --n-period"
    return early, middle, late


def _continuation(d1, d2, n1, n2, times=1):
    """d1.d2 / d1.d1 without the expected contribution of noise (n1, n2: simulated), counted `times` times"""
    return ((d1 * d2).sum(-1) - times * (n1 * n2).sum(1).mean()) / ((d1**2).sum(-1) - times * (n1**2).sum(1).mean())


def continuation(days, n_period):
    """see 3. at the top"""
    early, middle, late = _periods(days.ages, n_period)

    def changes(m, middle=middle):
        e, c, l = (m[..., i, :].mean(-2) for i in (early, middle, late))
        return c - e, l - c

    (d1, d2), (n1, n2) = changes(days.m), changes(days.noise)
    p_first = float(_p(((n1 / days.sd0) ** 2).sum(1), ((d1 / days.sd) ** 2).sum()))
    whole = {"p_early_change": p_first, "continuation": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_return": np.nan}
    if p_first < 0.05:
        c = _continuation(d1, d2, n1, n2)
        again = _continuation(d1 + n1, d2 + n2, n1, n2, 2)
        level = _continuation(d1 + n1, n2, n1, n2)
        whole |= {"continuation": float(c), "ci_low": float(np.percentile(again, 2.5)),
                  "ci_high": float(np.percentile(again, 97.5)), "p_return": float(_p(-level, -c))}
    p1, p2 = (_p(np.abs(n / days.sd0).max(1)[:, None], np.abs(d / days.sd)[None]) for d, n in ((d1, n1), (d2, n2)))
    a, b, same = p1 < 0.05, p2 < 0.05, d1 * d2 > 0
    course = np.select([a & b & same, a & b & ~same, a, b], ["continues", "returns", "early only", "late only"], "no change")
    whole |= {f"share_{k.replace(' ', '_')}": float((course == k).mean()) for k in ("continues", "returns", "early only", "late only")}
    scan = []
    for start in range(n_period, days.n - 2 * n_period + 1):
        mid = np.arange(start, start + n_period)
        (e1, e2), (k1, k2) = changes(days.m, mid), changes(days.noise, mid)
        signal = (e1**2).sum() > 2 * (k1**2).sum(1).mean()
        gap1, gap2 = days.ages[mid].mean() - days.ages[early].mean(), days.ages[late].mean() - days.ages[mid].mean()
        scan.append({"middle_age": days.ages[mid].mean(), "continuation": _continuation(e1, e2, k1, k2) if signal else np.nan,
                     "if_linear": gap2 / gap1})
    return whole, {"early_change": d1, "early_se": n1.std(0), "late_change": d2, "late_se": n2.std(0), "course": course}, scan


# ---- moving average


def _moving_average(Z, start, alpha):
    """exponential moving average over all renditions of a list of days, from `start` on"""
    y, _ = lfilter([alpha], [1, alpha - 1], np.concatenate(Z), axis=0, zi=(1 - alpha) * start[None])
    return np.split(y, np.cumsum([len(z) for z in Z])[:-1])


def _longest(z, run):
    """for each window of `run` days in a row (second to last axis): how far out the least extreme of them is, on one side"""
    w = np.lib.stride_tricks.sliding_window_view(z, run, axis=-2)
    return np.maximum(w.min(-1), (-w).min(-1))


def onset(days, Z, alpha, n_baseline, run):
    """see 1. at the top. Z: list of renditions x points"""
    base = days.m[:n_baseline].mean(0)
    average = _moving_average(Z[n_baseline:], base, alpha)
    z = (np.stack([a[-1] for a in average]) - base) / days.sd
    noise, keep = days.noise, (1 - alpha) ** np.array([len(x) for x in Z])
    base0 = noise[:, :n_baseline].mean(1)
    state, z0 = base0, []
    for d in range(n_baseline, days.n):
        state = keep[d] * state + (1 - keep[d]) * noise[:, d]
        z0.append((state - base0) / days.sd0)
    z0 = np.stack(z0, 1)
    limit = np.percentile(_longest(z0, run).max((1, 2)), 95)
    ages = days.ages[n_baseline:]

    def first(out):  # windows x points -> age at the start of the first window that is out
        return np.where(out.any(0), ages[out.argmax(0)], np.nan)

    size, size0 = np.sqrt((z**2).mean(-1))[:, None], np.sqrt((z0**2).mean(-1))[..., None]
    whole0 = _longest(size0, run).max((1, 2))
    whole = _longest(size, run)
    result = {"onset_age": float(first(whole > np.percentile(whole0, 95))[0]), "p_change": float(_p(whole0, whole.max()))}
    return result, {"onset_age": first(_longest(z, run) > limit)}, [np.repeat(base[None], 1, 0)] + average


# ---- within a day and overnight


def _flip_test(x, rng, n=20000):
    if len(x) <= 12:
        return sign_flip(x)
    null = np.abs(rng.choice([-1.0, 1.0], size=(n, len(x))) @ x)
    return float(_p(null, abs(x.sum())))


def day_and_night(days, Z, n, rng, block=5):
    """see 4. at the top. Renditions in a row are not independent: blocks of `block` are the units of noise within a day"""
    blocks = np.arange(n) // block
    first = [_Mean(z[:n], blocks) if len(z) >= n else None for z in Z]
    last = [_Mean(z[-n:], blocks) if len(z) >= n else None for z in Z]
    apart = [len(z) >= 2 * n for z in Z]
    rows, pairs = [], []
    for d in range(days.n):
        near = [[i for i in range(days.n) if 2 <= s * (days.ages[i] - days.ages[d]) <= 4] for s in (-1, 1)]
        direction = days.m[near[1]].mean(0) - days.m[near[0]].mean(0) if all(near) else np.full(days.m.shape[1], np.nan)
        direction = direction / np.sqrt((direction**2).mean())
        row = {"age": days.ages[d], "n": len(Z[d])}
        if apart[d]:
            row |= {"within_size": _size(first[d], last[d]), "within_progress": ((last[d].mean - first[d].mean) * direction).mean()}
        if d and first[d] and last[d - 1] and days.ages[d] - days.ages[d - 1] == 1:
            night = first[d].mean - last[d - 1].mean
            row |= {"overnight_size": _size(last[d - 1], first[d]), "overnight_progress": (night * direction).mean()}
            if apart[d - 1]:
                a, b = first[d - 1], last[d - 1]
                within = b.mean - a.mean
                pairs.append([(within * night + b.var).sum(), (within**2 - a.var - b.var).sum()])
        rows.append(row)
    table = pd.DataFrame(rows).reindex(columns=["age", "n", "within_size", "within_progress", "overnight_size", "overnight_progress"])
    whole = {}
    for k in ("within", "overnight"):
        x = table[f"{k}_progress"].dropna().to_numpy()
        whole |= {f"{k}_size": table[f"{k}_size"].mean(), f"{k}_progress": x.mean() if len(x) else np.nan,
                  f"{k}_n_days": len(x), f"p_{k}": _flip_test(x, rng) if len(x) else np.nan}
    if len(pairs) > 4:
        pairs = np.array(pairs)
        draws = pairs[rng.integers(len(pairs), size=(5000, len(pairs)))].sum(1)
        ok = draws[:, 1] > 0
        if pairs[:, 1].sum() > 0 and ok.mean() > 0.975:  # there is change within days to undo
            low, high = np.percentile(draws[ok, 0] / draws[ok, 1], [2.5, 97.5])
            whole |= {"night_continuation": pairs[:, 0].sum() / pairs[:, 1].sum(), "night_ci_low": low, "night_ci_high": high}
    return whole, table


# ---- all of it


def analyze(data_dir, save_dir, syllables="A,B,C,D", hatch_date=20211221, alpha=0.001, n_baseline=5, run=3, n_period=5, n=50,
            df=5, n_sim=2000, seed=0):
    """see the top of this file"""
    os.makedirs(save_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    syllables = syllables.split(",") if isinstance(syllables, str) else list(syllables)
    whole, by_time, by_day, scans, drawn = [], [], [], [], {}
    for s in syllables:
        ages, X = _read(os.path.join(data_dir, FILE.format(s)), hatch_date)
        counts = np.array([len(x) for x in X])
        assert counts.min() > 1, f"syllable {s}: a day with fewer than 2 renditions: {dict(zip(ages, counts))}"
        capped = (counts == counts.max()).sum()
        if capped > 2:
            print(f"WARNING: syllable {s}: {capped} of {len(ages)} days have exactly {counts.max()} renditions, so there was a "
                  "maximum. If these are the first of the day, the 'last' renditions are not from the evening: run `verify`")
        if (2 - alpha) / alpha < np.median(counts):
            print(f"WARNING: alpha {alpha} averages less than a day, but the limits for onset are for noise between days")
        sd = np.sqrt(np.mean([x.var(0, ddof=1).mean(1) for x in X], axis=0))
        Z = [(x / sd[:, None]).reshape(len(x), -1) for x in X]
        days = _Days(ages, np.stack([z.mean(0) for z in Z]), df, n_sim, rng)
        if days.rho > 0.7:
            print(f"WARNING: syllable {s}: days are very alike even after the smooth curve (rho {days.rho:.2f}). Learning may be more "
                  "abrupt than the curve can follow, and is then missed: compare --df 7 and 9")
        started, onset_t, average = onset(days, Z, alpha, n_baseline, run)
        linear, linear_t = linearity(days)
        cont, cont_t, scan = continuation(days, n_period)
        daily, table = day_and_night(days, Z, n, rng)
        whole.append({"syllable": s, "n_days": len(ages), "n_renditions": int(counts.sum()), "rho": days.rho, **started, **linear, **cont, **daily})
        by_time.append(pd.DataFrame({"syllable": s, "latent": np.repeat(LATENTS, N_POINTS),
                                     "time": np.tile(np.linspace(0, 1, N_POINTS), 2), "sd": np.repeat(sd, N_POINTS),
                                     **onset_t, **linear_t, **cont_t}))
        by_day.append(table.assign(syllable=s))
        scans.append(pd.DataFrame(scan).assign(syllable=s))
        every = max(1, int(counts.sum()) // 150)
        steps = np.concatenate([np.column_stack([np.full(len(a), age), a]) for age, a in zip(ages[n_baseline - 1:], average)])
        drawn[s] = steps[::every, 0], steps[::every, 1:].reshape(-1, 2, N_POINTS) * sd[:, None]
    whole, by_time, by_day, scans = pd.DataFrame(whole), *(pd.concat(t, ignore_index=True) for t in (by_time, by_day, scans))
    for p in ("p_change", "p_not_linear", "p_return", "p_within", "p_overnight"):
        ok = whole[p].notna()
        whole.loc[ok, p + "_holm"] = holm(whole.loc[ok, p])
    for name, t in (("syllables", whole), ("by_time", by_time), ("day_and_night", by_day), ("continuation_by_middle", scans)):
        t.to_csv(os.path.join(save_dir, name + ".csv"), index=False)
    print(whole.set_index("syllable").T.to_string(float_format=lambda v: f"{v:.3g}"))
    _plot_learning(drawn, by_time, whole, os.path.join(save_dir, "learning.svg"))
    _plot_return(by_time, whole, os.path.join(save_dir, "continuation.svg"))
    _plot_day_night(by_day, whole, os.path.join(save_dir, "day_and_night.svg"))


# ---- can one day be predicted from the days before?


def _boot_ratio(top, bottom, rng, block=3, n=4000):
    """95% interval of sum(top) / sum(bottom), resampling blocks of neighbouring days"""
    k = len(top)
    starts = rng.integers(k, size=(n, int(np.ceil(k / block))))
    i = ((starts[:, :, None] + np.arange(block)) % k).reshape(n, -1)[:, :k]
    return np.percentile(np.asarray(top)[i].sum(1) / np.asarray(bottom)[i].sum(1), [2.5, 97.5])


def _skill(target, guess, rng):
    """1 - error / size of target, with guess scaled by a factor fitted on the other days"""
    tg, gg, tt = (target * guess).sum(1), (guess**2).sum(1), (target**2).sum(1)
    b = (tg.sum() - tg) / (gg.sum() - gg)
    error = tt - 2 * b * tg + b**2 * gg
    low, high = _boot_ratio(error, tt, rng)
    return {"value": 1 - error.sum() / tt.sum(), "ci_low": 1 - high, "ci_high": 1 - low, "n": len(target)}


def _similarity(D, V, ages, lag):
    """noise-corrected correlation of daily patterns `lag` days apart; and the pairs"""
    pairs = [(i, j) for i in range(len(ages)) for j in range(i, len(ages)) if ages[j] - ages[i] == lag]
    if len(pairs) < 5:
        return np.nan, []
    i, j = np.array(pairs).T
    size = np.sum(D**2 - V, axis=1)
    bottom = size[i].sum() * size[j].sum() if min(size[i].sum(), size[j].sum()) > 0 else np.nan
    return (D[i] * D[j]).sum() / np.sqrt(bottom), pairs


def predict(ages, Z, n, rng, n_perm=2000, max_lag=10, history=(1, 3, 5), block=5):
    """Z: one array (renditions x features) per day, in SD. Rows of 'what', 'days' (lag, g or k), value, interval, p, n"""
    rows, add = [], lambda what, days, **k: rows.append({"what": what, "days": days, **k})
    blocks = np.arange(n) // block
    full = [d for d in range(len(ages)) if len(Z[d]) >= 2 * n]
    first, last = ({d: _Mean(z, blocks) for d, z in ((d, Z[d][s]) for d in full)} for s in (slice(None, n), slice(-n, None)))
    a = ages[full]
    D, V = np.stack([last[d].mean - first[d].mean for d in full]), np.stack([last[d].var + first[d].var for d in full])

    for lag in range(1, max_lag + 1):
        value, pairs = _similarity(D, V, a, lag)
        if not pairs:
            continue
        gram, (i, j) = D @ D.T, np.array(pairs).T
        flips = rng.choice([-1.0, 1.0], size=(n_perm, len(D)))
        add("daily pattern: similarity", lag, value=value, n=len(pairs),
            p=float(_p(np.abs((flips[:, i] * flips[:, j]) @ gram[i, j]), abs(gram[i, j].sum()))))
    at = {age: x for x, age in enumerate(a)}
    targets = [t for t in a if all(t - h in at for h in range(1, max(history) + 1))]
    if len(targets) > 5:
        now = [at[t] for t in targets]
        possible = 1 - V[now].sum() / (D[now] ** 2).sum()
        for k in history:
            guess = np.stack([D[[at[t - h] for h in range(1, k + 1)]].mean(0) for t in targets])
            add("daily pattern: skill", k, **_skill(D[now], guess, rng), possible=possible)

    m, at = np.stack([z.mean(0) for z in Z]), {age: x for x, age in enumerate(ages)}
    for g in (1, 3):
        days = [t for t in ages if all(x in at for x in (t - 1 - g, t - 1, t, t + g))]
        if len(days) < 6:
            continue
        index = np.array([[at[t - 1 - g], at[t - 1], at[t], at[t + g]] for t in days])
        gram = m @ m.T

        def corr(order):
            q, w, e, r = order[index].T
            top = gram[w, r] - gram[w, e] - gram[q, r] + gram[q, e]
            return top.sum() / np.sqrt((gram[w, w] - 2 * gram[w, q] + gram[q, q]).sum() * (gram[r, r] - 2 * gram[r, e] + gram[e, e]).sum())

        value = corr(np.arange(len(m)))
        null = np.array([corr(rng.permutation(len(m))) for _ in range(n_perm)])
        add("direction: similarity", g, value=value, p=float(_p(np.abs(null), abs(value))), n=len(days))
    longest = 7
    targets = [t for t in ages if all(t - h in at for h in range(1, longest + 1))]
    if len(targets) > 5:
        yesterday = np.stack([m[at[t - 1]] for t in targets])
        target = np.stack([m[at[t]] for t in targets]) - yesterday
        for k in (3, 5, longest):
            past = np.stack([[m[at[t - h]] for h in range(k, 0, -1)] for t in targets])  # targets x days x features
            x = np.arange(k) - (k - 1) / 2
            slope = np.einsum("d,tdf->tf", x, past) / (x**2).sum()
            add("day mean: skill of trend", k, **_skill(target, slope, rng))
            add("day mean: skill of average", k, **_skill(target, past.mean(1) - yesterday, rng))

    jumps = {}
    for x, d in enumerate(full):
        if x and ages[d] - ages[full[x - 1]] == 1:
            each = [_size(k[full[x - 1]], k[d]) for k in (first, last)]
            sq = np.mean(np.sign(each) * np.square(each))
            jumps[ages[d]] = np.sign(sq) * np.sqrt(abs(sq))
    v = np.array(list(jumps.values()))
    if len(v):
        low, high = np.percentile(v, [5, 95])
        add("jump: median, and 5-95% of days", 1, value=np.median(v), ci_low=low, ci_high=high, n=len(v))
        up = [jumps[t] - jumps[t - 1] for t in jumps if t - 1 in jumps]
        if len(up):
            low, high = np.percentile(up, [5, 95])
            add("jump minus the jump before: median, and 5-95%", 1, value=np.median(up), ci_low=low, ci_high=high, n=len(up))
    return pd.DataFrame(rows).reindex(columns=["what", "days", "value", "ci_low", "ci_high", "p", "possible", "n"])


@plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
def _plot_predictability(table, path):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained")
    syllables = list(table.syllable.unique())
    colors = dict(zip(syllables, ("#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#e34948", "#a3a29c")))
    panels = (("daily pattern: similarity", "Is the daily pattern the same?", "Days apart", "Similarity (1: same)"),
              ("daily pattern: skill", "Daily pattern from the last days", "Days used", "Skill (0: no use)"),
              ("day mean: skill of trend", "Next day from the recent trend", "Days used", "Skill (0: no use)"))
    for ax, (what, title, xlabel, ylabel) in zip(axs, panels):
        for i, s in enumerate(syllables):
            t = table[(table.syllable == s) & (table.what == what)]
            x = t.days + (i - (len(syllables) - 1) / 2) * 0.12
            if t.ci_low.notna().any():
                ax.vlines(x, t.ci_low, t.ci_high, color=colors[s], lw=1.5)
                ax.plot(x, t.value, "o", color=colors[s], ms=6, mec="white", label=s)
            else:
                ax.plot(t.days, t.value, "-o", color=colors[s], ms=5, mec="white", lw=1.5, label=s)
        ax.axhline(0, color=GRID, lw=0.8, ls=":")
        format_axis(ax, title=title, xlabel=xlabel, ylabel=ylabel)
        ax.set_xticks(sorted(table[table.what == what].days.unique()))
    axs[0].legend(frameon=False, ncols=len(syllables), fontsize=8, title="Syllable", title_fontsize=8)
    _save(fig, path)


def predictability(data_dir, save_dir, syllables="A,B,C,D", hatch_date=20211221, n=50, n_perm=2000, seed=0):
    """see 5. at the top of this file. data_dir: with the files made by `embed`"""
    os.makedirs(save_dir, exist_ok=True)
    rng, tables = np.random.default_rng(seed), []
    for s in syllables.split(",") if isinstance(syllables, str) else syllables:
        ages, X = _read(os.path.join(data_dir, FILE.format(s)), hatch_date)
        sd = np.sqrt(np.mean([x.var(0, ddof=1).mean(1) for x in X], axis=0))
        tables.append(predict(ages, [(x / sd[:, None]).reshape(len(x), -1) for x in X], n, rng, n_perm).assign(syllable=s))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(os.path.join(save_dir, "predictability.csv"), index=False)
    print(table.pivot(index=["what", "days"], columns="syllable", values="value").round(2).to_string())
    print("\np values")
    print(table.dropna(subset="p").pivot(index=["what", "days"], columns="syllable", values="p").round(3).to_string())
    _plot_predictability(table, os.path.join(save_dir, "predictability.svg"))


# ---- is the saved file what we think it is?


def _start_time(path):
    """
    hours since midnight, from the file name: ..._<yearmonthday>_<hourminutesecond>..., e.g. recording_20220310_163043nrd.wav, or
    ..._<month>_<day>_<hour>_<minute>_<second>
    """
    name = os.path.basename(path)
    t = re.search(r"(?<!\d)\d{8}_(\d\d)(\d\d)(\d\d)(?!\d)", name) or re.search(r"_\d+_\d+_(\d+)_(\d+)_(\d+)\D*$", name)
    assert t, f"no recording time in the name of {path}"
    hour, minute, second = map(int, t.groups())
    assert hour < 24 and minute < 60 and second < 60, f"not a time of day in the name of {path}"
    return hour + minute / 60 + second / 3600


def _cut(bird_dir, day, syllable, padding, extend=False):
    """
    one item per recording with this syllable, in order of time: sampling rate, audio, start (hours), and a table of onset, offset and
    samples of context available before and after (at most `padding` s)
    extend: every offset is moved so that all renditions in a recording are as long as the longest one
    """
    for wav in sorted(glob.glob(os.path.join(bird_dir, "data", str(day), "denoised", "*.wav")), key=_start_time):
        segments = os.path.join(bird_dir, "labeled_syllables", str(day), f"denoised_segments_syllables{syllable}",
                                os.path.basename(wav)[:-4] + ".txt")
        if not os.path.isfile(segments) or not os.path.getsize(segments):
            continue
        onoffs = np.loadtxt(segments, usecols=(0, 1), ndmin=2)
        if not len(onoffs):
            continue
        onoffs = onoffs[np.argsort(onoffs[:, 0])]
        if extend:
            onoffs[:, 1] = onoffs[:, 0] + (onoffs[:, 1] - onoffs[:, 0]).max()
        sr, y = _read_wav(wav)
        pad, rows = int(round(padding * sr)), []
        for on, off in onoffs:
            a, b = int(round(on * sr)), int(round(off * sr))
            if a >= 0 and b <= len(y) and off - on > 0.05:
                rows.append((a, b, min(pad, a), min(pad, len(y) - b)))
        if rows:
            yield sr, y, _start_time(wav), rows


def _latents(model, bird_dir, day, syllable, padding, smooth_len, extend=False, batch=256):
    """renditions x latents x 200, and their time of day (hours), duration (s), and loudness (dB)"""
    X, info, audio, cut = [], [], [], []

    def flush():
        for o, g, (left, right) in zip(*embed_vocalizations(model, audio, sr, smooth_len_s=smooth_len), cut):
            grid = np.linspace(0, 1, 200)
            X.append([np.interp(grid, np.linspace(0, 1, len(x) - left - right), x[left : len(x) - right]) for x in (o, g)])
        audio.clear(), cut.clear()

    for sr, y, start, rows in _cut(bird_dir, day, syllable, padding, extend):
        for a, b, left, right in rows:
            audio.append(_to_float(y[a - left : b + right])[None, :, None])
            cut.append((left, right))
            rms = np.sqrt(np.mean(_to_float(y[a:b]).astype(float) ** 2))
            info.append((start + a / sr / 3600, (b - a) / sr, 20 * np.log10(rms + 1e-12)))
            if len(audio) == batch:
                flush()
    if audio:
        flush()
    return np.array(X), np.array(info)


def embed(save_dir, bird_dir, model_path, syllables="A,B,C,D", padding=0.2, smooth_len=0.005, device="cuda"):
    """
    omega and gamma of every rendition on every day, in order of time, from onset to offset, in files that `analyze` reads
    (--data-dir SAVE). Finished days are not redone
    """
    syllables = syllables.split(",") if isinstance(syllables, str) else list(syllables)
    os.makedirs(os.path.join(save_dir, "days"), exist_ok=True)
    days = sorted(int(d) for d in os.listdir(os.path.join(bird_dir, "data")) if re.fullmatch(r"2\d{7}", d))
    assert days, f"no folders named YYYYMMDD in {os.path.join(bird_dir, 'data')}"
    settings = {"bird_dir": bird_dir, "model_path": model_path, "padding": padding, "smooth_len": smooth_len}
    settings_path = os.path.join(save_dir, "embed_settings.json")
    if os.path.isfile(settings_path):
        assert json.load(open(settings_path)) == settings, f"{save_dir} was made with other settings; use a new folder"
    with open(settings_path, "w") as f:
        json.dump(settings, f, indent=2)
    model, _ = load_best_model(resolve_model_path(model_path), device=device)
    for s in syllables:
        out = {k: [] for k in ("omega", "gamma", "days", "hours", "duration", "loudness")}
        for day in days:
            path = os.path.join(save_dir, "days", f"{s}_{day}.npz")
            if not os.path.isfile(path):
                X, info = _latents(model, bird_dir, day, s, padding, smooth_len)
                np.savez(path + ".tmp.npz", X=X, info=info)
                os.replace(path + ".tmp.npz", path)
            with np.load(path) as z:
                X, info = z["X"], z["info"]
            if len(X):
                for k, v in zip(out, (X[:, 0], X[:, 1], day, *info.T)):
                    out[k].append(v)
        assert out["days"], f"no renditions of syllable {s} in {bird_dir}"
        with open(os.path.join(save_dir, FILE.format(s)), "wb") as f:
            pickle.dump(out, f)
        n, first, last = (np.array([g(h) for h in out["hours"]]) for g in (len, np.min, np.max))
        print(f"syllable {s}: {len(n)} days, {n.sum()} renditions ({n.min()}-{n.max()} a day), from {np.median(first):.1f} to "
              f"{np.median(last):.1f} h (median)")


def verify(data_dir, save_dir, bird_dir, model_path, syllable="A", day=20220310, padding=0.2, smooth_len=0.005, device="cuda"):
    """
    recomputes all renditions of one day, and finds each saved rendition among them. Twice: cut from onset to offset, and as the
    loader did until May 2026 (all renditions in a recording as long as the longest one)
    bird_dir: with data/<day>/denoised/*.wav and labeled_syllables/<day>/denoised_segments_syllables<syllable>/*.txt
    padding, smooth_len: as when the files were made
    """
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(data_dir, FILE.format(syllable)), "rb") as f:
        d = pickle.load(f)
    i = [int(x) for x in d["days"]].index(int(day))
    saved = np.stack([_shrink(np.asarray(d[k][i], float)) for k in LATENTS], 1)
    model, _ = load_best_model(resolve_model_path(model_path), device=device)
    results = {}
    for name, extend in (("onset to offset", False), ("as long as the longest in the recording", True)):
        new, info = _latents(model, bird_dir, day, syllable, padding, smooth_len, extend)
        assert len(new), "found no renditions: check --bird-dir, --syllable and --day"
        new, hours = np.stack([_shrink(new[:, k]) for k in (0, 1)], 1), info[:, 0]
        sd = new.std(0).mean(1)[:, None]
        a, b = ((x / sd).reshape(len(x), -1) for x in (saved, new))
        distance = np.sqrt(np.maximum((a**2).mean(1)[:, None] + (b**2).mean(1) - 2 * a @ b.T / a.shape[1], 0))
        match, error = distance.argmin(1), distance.min(1)
        found = error < 0.1
        r = {"n_saved": len(saved), "n_in_recordings": len(new), "share_of_saved_found": float(found.mean()),
             "median_error_sd": float(np.median(error)),
             "corr_of_daily_means": {k: float(np.corrcoef(saved[:, j].mean(0), new[:, j].mean(0))[0, 1]) for j, k in enumerate(LATENTS)},
             "hours_in_recordings": [float(hours.min()), float(hours.max())]}
        if found.sum() > 2:
            r |= {"order_vs_time": float(spearmanr(np.flatnonzero(found), hours[match[found]])[0]),
                  "hours_saved": [float(hours[match[found]].min()), float(hours[match[found]].max())]}
        results[name] = r
    best = max(results, key=lambda k: results[k]["share_of_saved_found"])
    r = results[best]
    with open(os.path.join(save_dir, f"verify_{syllable}_{day}.json"), "w") as f:
        json.dump({"best": best, **results}, f, indent=2)
    print(json.dumps(results, indent=2))
    if r["share_of_saved_found"] <= 0.95:
        print(f"same model and settings: NO, only {r['share_of_saved_found']:.0%} of saved renditions are reproduced, so their order and "
              "hours cannot be judged. Use `embed`")
        return
    print("same model and settings: yes\nrenditions were cut:", best)
    print("in order of time:", "yes" if r["order_vs_time"] > 0.99 else "NO")
    print("whole day covered:", "yes" if r["hours_saved"][1] > r["hours_in_recordings"][1] - 1 else "NO: ignore within-day and overnight results")


# ---- figures


def _bars(ax, time, where, color, height):
    """a bar above the axis for the time points in `where`"""
    ax.plot(time, np.where(where, height, np.nan), color=color, lw=3, transform=ax.get_xaxis_transform(), clip_on=False,
            solid_capstyle="butt")


def _save(fig, path):
    fig.savefig(path, transparent=True, bbox_inches="tight")
    plt.close(fig)


def _latent_legend(fig):
    handles = [plt.Line2D([], [], color=c, lw=2, label=rf"$\{k}$") for k, c in zip(LATENTS, (OMEGA, GAMMA))]
    fig.legend(handles=handles, frameon=False, ncols=2, loc="outside upper right", fontsize=10)


def _plot_learning(drawn, by_time, whole, path):
    """moving averages (as in the draft), onset and slope across the syllable"""
    fig, axs = plt.subplots(len(drawn), 3, figsize=(12, 2.9 * len(drawn) + 0.5), squeeze=False, layout="constrained")
    ages = np.concatenate([a for a, _ in drawn.values()])
    norm = plt.Normalize(ages.min(), ages.max())
    for row, (s, (age, average)) in zip(axs, drawn.items()):
        for a, (o, g) in zip(age, average):
            row[0].plot(o, g, color=plt.cm.plasma(norm(a)), alpha=0.35, lw=1, rasterized=True)
        format_axis(row[0], title=f"Syllable {s}", xlabel=r"$\omega$", ylabel=r"$\gamma$")
        w = whole.set_index("syllable").loc[s]
        for k, (latent, color) in enumerate(zip(LATENTS, (OMEGA, GAMMA))):
            t = by_time[(by_time.syllable == s) & (by_time.latent == latent)]
            row[1].plot(t.time, t.onset_age, ".", color=color, ms=7)
            row[2].plot(t.time, t.slope_per_day, color=color, lw=2)
            row[2].fill_between(t.time, t.slope_per_day - t.slope_se, t.slope_per_day + t.slope_se, color=color, alpha=0.2, lw=0)
            _bars(row[2], t.time, t.slope_p < 0.05, color, 1.02 + 0.04 * k)
        if np.isfinite(w.onset_age):
            row[1].axhline(w.onset_age, color=GRID, lw=1, ls="--", zorder=0)
        row[1].set_ylim(ages.min(), ages.max() + 1)
        row[2].axhline(0, color=GRID, lw=0.8, ls=":")
        format_axis(row[1], xlabel="Time in syllable", ylabel="Onset of change (dph)")
        format_axis(row[2], xlabel="Time in syllable", ylabel="Linear change (SD / day)")
        row[2].set_title(f"{w.linear_share:.0%} linear, p = {w.p_not_linear:.2g}", fontsize=10, pad=15)
        for ax in row[1:]:
            ax.set_xlim(0, 1)
    fig.colorbar(plt.cm.ScalarMappable(norm, "plasma"), ax=axs[:, 0], label="Age (dph)", location="left", shrink=0.5)
    _latent_legend(fig)
    _save(fig, path)


def _plot_return(by_time, whole, path):
    """early and late change across the syllable; shaded where the late change takes back the early one"""
    early, late = "#eb6834", "#4a3aa7"
    fig, axs = plt.subplots(len(whole), 2, figsize=(9, 2.3 * len(whole) + 0.5), squeeze=False, sharex=True, layout="constrained")
    for row, (_, w) in zip(axs, whole.iterrows()):
        for ax, latent in zip(row, LATENTS):
            t = by_time[(by_time.syllable == w.syllable) & (by_time.latent == latent)]
            ax.axhline(0, color=GRID, lw=0.8, ls=":")
            for k, color in (("early", early), ("late", late)):
                y, se = t[f"{k}_change"], t[f"{k}_se"]
                ax.plot(t.time, y, color=color, lw=2)
                ax.fill_between(t.time, y - se, y + se, color=color, alpha=0.2, lw=0)
            ax.fill_between(t.time, 0, 1, where=t.course == "returns", color=GRID, alpha=0.3, lw=0, transform=ax.get_xaxis_transform())
            format_axis(ax, title=rf"$\{latent}$" if w.name == 0 else "", ylabel=f"Syllable {w.syllable}\nchange (SD)" if latent == "omega" else "")
            ax.set_xlim(0, 1)
        if np.isfinite(w.continuation):
            row[1].text(1.02, 0.5, f"continuation\n{w.continuation:.2f} [{w.ci_low:.2f}, {w.ci_high:.2f}]\np(return) = {w.p_return:.2g}",
                        transform=row[1].transAxes, va="center", fontsize=9, color=INK)
    for ax in axs[-1]:
        ax.set_xlabel("Time in syllable")
    handles = [plt.Line2D([], [], color=c, lw=2, label=l) for c, l in ((early, "Early to middle"), (late, "Middle to late"))]
    fig.legend(handles=[*handles, plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.3, lw=0, label="Returns")], frameon=False, ncols=3,
               loc="outside upper center", fontsize=9)
    _save(fig, path)


def _plot_day_night(by_day, whole, path):
    day, night = "#eda100", "#4a3aa7"
    fig, axs = plt.subplots(1, len(whole), figsize=(3.1 * len(whole) + 0.5, 3.4), squeeze=False, sharey=True, layout="constrained")
    for ax, (_, w) in zip(axs[0], whole.iterrows()):
        t = by_day[by_day.syllable == w.syllable]
        ax.axhline(0, color=GRID, lw=0.8, ls=":")
        for k, color in (("within", day), ("overnight", night)):
            ax.plot(t.age, t[f"{k}_progress"], "o", color=color, ms=6, mec="white", mew=0.8)
            ax.axhline(w[f"{k}_progress"], color=color, lw=2)
        format_axis(ax, title=f"Syllable {w.syllable}", xlabel="Age (dph)", ylabel="Change along learning\ndirection (SD)" if ax is axs[0, 0] else "")
        ax.text(0.02, 0.98, f"p = {w.p_within:.2g} (day), {w.p_overnight:.2g} (night)", transform=ax.transAxes, va="top", fontsize=8, color=INK)
    values = by_day[["within_progress", "overnight_progress"]].to_numpy()
    low, high = min(np.nanmin(values), 0), max(np.nanmax(values), 0)
    axs[0, 0].set_ylim(low - 0.06 * (high - low), high + 0.16 * (high - low))
    handles = [plt.Line2D([], [], color=c, lw=2, marker="o", mec="white", label=l) for c, l in ((day, "Within day"), (night, "Overnight"))]
    fig.legend(handles=handles, frameon=False, ncols=2, loc="outside upper right", fontsize=9)
    _save(fig, path)


if __name__ == "__main__":
    fire.Fire({"embed": embed, "analyze": analyze, "predictability": predictability, "verify": verify})

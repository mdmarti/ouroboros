"""
Learning within a day, with and without muscimol in the song basal ganglia (plan item B2), in the birds of Qi et al. 2025.

For every syllable and day, the first 50 renditions of the day are compared to the last 50, as for the predicted age. The
day before muscimol is the saline control. Syllables are only ever compared to themselves.

    P=/home/mmartinez/servers/pearson
    python -m analysis_scripts.muscimol_analysis run \\
        --data-dir $P/birds/mooney/muscimol/Microdialysis/Muscimol --save-dir NEW_FOLDER \\
        --model-prefix $P/miles/models/ouroboros/musci_4_17_final_

Commands (all but `embed` run without a GPU)
    select   which renditions are compared, and how many there are   -> SAVE/renditions.csv, days.csv
    embed    omega (Hz) and gamma of those renditions                -> SAVE/trajectories/<bird>_<syllable>.npz
    analyze  everything below                                        -> SAVE/results/
    jump     is there a break in the song on the muscimol day? From the same trajectories -> SAVE/results/jumps.csv, jump_tests.csv,
             jump.svg
    run      select, embed and analyze

Trajectories
------------
Audio is scaled as in training, the 50 ms of context on both sides are cut off again, and each rendition is resampled to 100
points from onset to offset. omega and gamma are divided by their SD across renditions of the same half-day (averaged over
time), one number per syllable, so that they can be combined and compared between syllables.

Measures of one day (last 50 minus first 50)
--------------------------------------------
    d_predicted_age  the measure of Qi et al., from the same renditions
    change           size of the difference between the mean trajectories: root mean square over time, in SD, over omega and
                     gamma together (also separately). Two means of 50 differ even if nothing changes, and more so the more
                     variable the song, which muscimol may alter. The expected size of that noise is therefore subtracted;
                     `change` is negative if the difference is smaller than expected from noise. `change_raw`: not subtracted
    progress         signed: the part of the difference that is along the syllable's learning direction. This is from the
                     first 50 of the first day to the last 50 of the last day before saline, so it knows nothing of the
                     saline day or later. Days used for it (`in_direction`) are left out of all tests of progress
    change_p         is there any change? Files, not renditions, are permuted between the first and last 50, since
                     renditions of a song bout are not independent
Duration, loudness and the hours between first and last 50 are reported in the same way: if they differ between saline and
muscimol too, they could be the reason for a difference in the others.

Jump (added after `analyze` showed no clear effect of muscimol: exploratory)
---------------------------------------------------------------------------
Muscimol was infused before lights on, so all songs of that day are with muscimol. If it disrupts what the anterior forebrain
pathway was doing, the song should differ more from the day before than it does normally.
    jump         size of the difference between two consecutive days at the same time of day (first 50 vs first 50, last 50 vs last
                 50, squares averaged), corrected for noise as `change` is. A daily rhythm, such as warming up, cancels
    main test    jump into muscimol (from saline) vs jump into saline (from the day before), syllables averaged within bird,
                 exact sign flip across birds. All else in jump_tests.csv is secondary: first and last 50, omega and gamma, variability
                 between renditions, and duration and loudness, which would be another explanation for a jump
A jump means that the song is different, not that learning is blocked.

Tests
-----
    saline_vs_muscimol.csv  syllables averaged within bird, then an exact sign flip test across birds. With 5 birds p cannot be
                            below 0.0625, so what each bird does matters more. `change` and `progress` are the main measures
    within_syllable.csv     when in the syllable the change is (p < 0.05, corrected for all times and both latents)
    recovery.csv            how much of a day's change is still there in the first 50 of later days: 1 all of it, 0 none.
                            Only for days with a change (change_p < 0.05). Saline to the next morning is the reference
    summary.json            also: does progress agree with predicted age, across days (each syllable's mean removed, days
                            permuted within syllable) and across renditions of the same half-day
"""

import glob
import itertools
import json
import os
import re

import fire
import numpy as np
import pandas as pd
from tqdm import tqdm

from analysis_scripts.common import format_axis, load_best_model, plt, resolve_model_path
from analysis_scripts.group_decoding import FRAME_S, _trajectories
from data.load_data import _read_wav

MUSCIMOL_DAY = {"blk445": 85, "blk446": 85, "blk447": 85, "red453": 80, "org666": 83}  # dph; saline is the day before
N_POINTS = 100
MIN_FRAMES = 20  # 1 ms each
CONTEXT = 0.05
LATENTS = ("omega", "gamma")
MEASURES = ("d_predicted_age", "change", "progress", "change_omega", "change_gamma", "change_raw", "d_duration_ms",
            "d_loudness_db", "hours_between")
SALINE, MUSCIMOL, OTHER, INK = "#2a78d6", "#e34948", "#a3a29c", "#52514e"


# ---- which renditions


def _number(column):
    """the csvs have units in most columns, e.g. '85.42 days'"""
    return pd.to_numeric(column.astype(str).str.strip().str.split(" ").str[0], errors="coerce")


def _role(day, muscimol_day):
    return {0: "muscimol", -1: "saline"}.get(day - muscimol_day, "before" if day < muscimol_day else "after")


def select(data_dir, save_dir, n=50, audio_subdir="double_denoised", audio_id="_cleaned.wav"):
    """the first and last n renditions of every syllable and day, among those that have audio"""
    os.makedirs(save_dir, exist_ok=True)
    chosen, days = [], []
    for bird, muscimol_day in MUSCIMOL_DAY.items():
        tables = sorted(glob.glob(os.path.join(data_dir, bird, "*_syll*.csv")))
        if not tables:
            print(f"WARNING: no *_syll*.csv for {bird} in {os.path.join(data_dir, bird)}")
        for table in tables:
            syllable = re.search(r"_syll([A-Za-z0-9]+)", os.path.basename(table)).group(1)
            t = pd.read_csv(table)
            t = pd.DataFrame({"bird": bird, "syllable": syllable, "day": _number(t.dph).astype(int), "age": _number(t.age),
                              "predicted_age": _number(t.predictedAge), "onset": _number(t.onsetInFile),
                              "offset": _number(t.offsetInFile), "file": t.file.str.split(".wav", regex=False).str[0]})
            for day, d in t.groupby("day"):
                folder = os.path.join(data_dir, bird, str(day), audio_subdir)
                present = set(os.listdir(folder)) if os.path.isdir(folder) else set()
                ok = (d.file + audio_id).isin(present) & (d.offset - d.onset >= MIN_FRAMES * FRAME_S) & d.age.notna()
                row = {"bird": bird, "syllable": syllable, "day": day, "role": _role(day, muscimol_day), "n_in_table": len(d),
                       "n_with_audio": int(ok.sum()), "n_predicted_age": int((ok & d.predicted_age.notna()).sum()),
                       "used": bool(ok.sum() >= 2 * n)}
                days.append(row)
                if row["used"]:
                    d = d[ok].sort_values(["age", "onset"], kind="stable")
                    d = pd.concat([d.iloc[:n].assign(part="first"), d.iloc[-n:].assign(part="last")])
                    d["audio_file"] = [os.path.join(folder, f + audio_id) for f in d.file]
                    chosen.append(d.assign(role=row["role"]))
    assert chosen, "no day has enough renditions with audio; check --data-dir, --audio-subdir and --audio-id"
    days, chosen = pd.DataFrame(days), pd.concat(chosen, ignore_index=True)
    off = (np.floor(chosen.age) != chosen.day).mean()
    if off > 0:
        print(f"WARNING: for {off:.1%} of renditions, age and dph are not the same day")
    days.to_csv(os.path.join(save_dir, "days.csv"), index=False)
    chosen.to_csv(os.path.join(save_dir, "renditions.csv"), index=False)
    print(days.to_string(index=False))
    for (bird, syllable), d in days[days.used].groupby(["bird", "syllable"]):
        missing = {"saline", "muscimol"} - set(d.role)
        if missing:
            print(f"WARNING: {bird} syllable {syllable}: too few renditions on the {' and '.join(sorted(missing))} day")
        if "before" not in set(d.role):
            print(f"WARNING: {bird} syllable {syllable}: no day before saline, so no learning direction and no `progress`")


# ---- trajectories


def _resample(x):
    return np.interp(np.linspace(0, 1, N_POINTS), np.linspace(0, 1, len(x)), x)


def embed(save_dir, model_prefix, device="cuda"):
    """model_prefix: the models' folders up to the bird's name; each bird has its own model. Finished files are not redone"""
    out_dir = os.path.join(save_dir, "trajectories")
    os.makedirs(out_dir, exist_ok=True)
    renditions = pd.read_csv(os.path.join(save_dir, "renditions.csv"))
    for bird, of_bird in renditions.groupby("bird"):
        todo = [(s, r) for s, r in of_bird.groupby("syllable") if not os.path.isfile(os.path.join(out_dir, f"{bird}_{s}.npz"))]
        if not todo:
            continue
        model, _ = load_best_model(resolve_model_path(model_prefix + bird), device=device)
        for syllable, rows in todo:
            X, loudness = np.full((len(rows), 2, N_POINTS), np.nan), np.full(len(rows), np.nan)
            files = rows.reset_index(drop=True).groupby("audio_file")
            for path, in_file in tqdm(files, desc=f"{bird} {syllable}"):
                sr, audio = _read_wav(path)
                for i, r in in_file.iterrows():
                    if r.offset * sr > len(audio) + 1:
                        continue  # the table does not fit this file
                    traj, *_ = _trajectories(model, audio, r.onset, r.offset, sr, CONTEXT, 1.0)
                    X[i] = [_resample(traj[k]) for k in LATENTS]
                    loudness[i] = 20 * np.log10(traj["rms"] + 1e-12)
            np.savez(os.path.join(out_dir, f"{bird}_{syllable}.npz"), X=X, loudness=loudness, onset=rows.onset, age=rows.age)


def _load(save_dir):
    """renditions with loudness, and their trajectories (renditions x latents x time, omega in Hz)"""
    renditions = pd.read_csv(os.path.join(save_dir, "renditions.csv"))
    X, renditions["loudness"] = np.full((len(renditions), 2, N_POINTS), np.nan), np.nan
    for (bird, syllable), r in renditions.groupby(["bird", "syllable"]):
        z = np.load(os.path.join(save_dir, "trajectories", f"{bird}_{syllable}.npz"))
        same = len(z["age"]) == len(r) and np.allclose(z["age"], r.age) and np.allclose(z["onset"], r.onset)
        assert same, f"trajectories/{bird}_{syllable}.npz was made from other renditions: delete it and rerun `embed`"
        X[r.index], renditions.loc[r.index, "loudness"] = z["X"], z["loudness"]
    ok = np.isfinite(X).all((1, 2))
    if not ok.all():
        print(f"WARNING: {(~ok).sum()} renditions left out: their times are beyond the end of the file")
    return renditions[ok].reset_index(drop=True), X[ok]


# ---- statistics of one comparison


class _Mean:
    """mean trajectory of a set of renditions, and its sampling variance, with files as the independent units"""

    def __init__(self, X, files):
        _, f = np.unique(files, return_inverse=True)
        self.n, self.n_files, self.mean = len(X), f.max() + 1, X.mean(0)
        self.sums = np.zeros((self.n_files, *X.shape[1:]))
        np.add.at(self.sums, f, X - self.mean)
        self.sizes = np.bincount(f)
        g = self.n_files
        self.var = (self.sums**2).sum(0) / self.n**2 * g / (g - 1) if g > 1 else np.full(self.mean.shape, np.nan)


def _root(x):
    return float(np.sign(x) * np.sqrt(np.abs(x)))


def _size(a, b, latent=slice(None)):
    """noise-corrected root mean square difference between two means"""
    return _root(((b.mean - a.mean)[latent] ** 2 - (a.var + b.var)[latent]).mean())


def _permute_files(a, b, n_perm, rng):
    """p for any difference between a and b, and for each latent and time (corrected for all of them)"""
    center = (a.n * a.mean + b.n * b.mean) / (a.n + b.n)
    sizes = np.concatenate([a.sizes, b.sizes])
    sums = np.concatenate([m.sums + m.sizes[:, None, None] * (m.mean - center) for m in (a, b)])  # around the common mean
    shape = sums.shape[1:]
    sums = sums.reshape(len(sums), -1)
    in_b = np.zeros((n_perm + 1, len(sizes)), bool)
    in_b[0, a.n_files :] = True  # as observed
    for k in range(1, n_perm + 1):
        in_b[k, rng.permutation(len(sizes))[: b.n_files]] = True
    d = in_b @ sums / (in_b @ sizes)[:, None] - ~in_b @ sums / (~in_b @ sizes)[:, None]
    scale = np.sqrt((sums**2).sum(0)) + 1e-12  # the same for all permutations
    total, peak = (d**2).mean(1), (np.abs(d) / scale).max(1)
    p_time = (peak[1:, None] >= np.abs(d[0]) / scale - 1e-12).sum(0)
    return (1 + (total[1:] >= total[0] - 1e-12).sum()) / (1 + n_perm), ((1 + p_time) / (1 + n_perm)).reshape(shape)


def _remaining(first, last, later):
    """how much of the change from `first` to `last` is still there in `later`; terms from noise in `first` removed"""
    d = last.mean - first.mean
    return float((((later.mean - first.mean) * d) - first.var).sum() / (d**2 - first.var - last.var).sum())


def sign_flip(x):
    """exact two-sided p for the mean of x being 0"""
    x = np.asarray(x, float)
    flips = np.array(list(itertools.product([1, -1], repeat=len(x))))
    return float((np.abs(flips @ x) >= np.abs(x.sum()) - 1e-12).mean())


def _within(x, labels):
    x = pd.Series(np.asarray(x, float))
    return (x - x.groupby(np.asarray(labels)).transform("mean")).to_numpy()


# ---- the analysis


def _analyze_syllable(r, X, n_perm, rng):
    """r: the renditions of one syllable. Returns rows for each day, day x time, and recovery; and r's projections"""
    r = r.reset_index(drop=True)
    parts = r.groupby(["day", "part"]).indices
    days = [d for d in sorted(r.day.unique()) if (d, "first") in parts and (d, "last") in parts]
    within = np.mean([X[i].var(0, ddof=1).mean(1) for i in parts.values()], axis=0)  # one per latent
    Z = X / np.sqrt(within)[None, :, None]
    means = {k: _Mean(Z[i], r.file.to_numpy()[i]) for k, i in parts.items()}
    role = r.groupby("day").role.first()
    before = [d for d in days if role[d] == "before"]
    direction = None
    if before:
        direction = means[before[-1], "last"].mean - means[before[0], "first"].mean
        direction = direction / np.sqrt((direction**2).mean())  # so that progress has the units of change

    rows, times, recovery = [], [], []
    for d in days:
        a, b = means[d, "first"], means[d, "last"]
        diff, se = b.mean - a.mean, np.sqrt(a.var + b.var)
        p, p_time = _permute_files(a, b, n_perm, rng)
        first, last = (r.iloc[parts[d, k]] for k in ("first", "last"))
        delta = {c: last[c].mean() - first[c].mean() for c in ("predicted_age", "loudness", "age")}
        rows.append({"day": d, "role": role[d], "in_direction": d in before, "d_predicted_age": delta["predicted_age"],
                     "change": _size(a, b), "change_omega": _size(a, b, 0), "change_gamma": _size(a, b, 1), "change_p": p,
                     "change_raw": float(np.sqrt((diff**2).mean())),
                     "progress": np.nan if direction is None else float((diff * direction).mean()),
                     "d_duration_ms": 1000 * ((last.offset - last.onset).mean() - (first.offset - first.onset).mean()),
                     "d_loudness_db": delta["loudness"], "hours_between": 24 * delta["age"],
                     "files_first": a.n_files, "files_last": b.n_files})
        times.append(pd.DataFrame({"day": d, "role": role[d], "latent": np.repeat(LATENTS, N_POINTS),
                                   "time": np.tile(np.linspace(0, 1, N_POINTS), 2), "difference": diff.ravel(),
                                   "se": se.ravel(), "p": p_time.ravel(),
                                   "difference_original_units": (diff * np.sqrt(within)[:, None]).ravel()}))
        if role[d] in ("saline", "muscimol") and p < 0.05:
            recovery += [{"changed_on": role[d], "day": d, "later_day": e, "days_later": e - d,
                          "remaining": _remaining(a, b, means[e, "first"])} for e in days
                         if e > d and (role[d] == "muscimol" or e == d + 1)]
    projection = np.full(len(r), np.nan) if direction is None else (Z * direction).mean((1, 2))
    return pd.DataFrame(rows), pd.concat(times), pd.DataFrame(recovery), projection


def _agreement(days, renditions, n_perm, rng):
    """does progress go with predicted age? Days the learning direction is from are left out"""
    out = {}
    d = days[~days.in_direction & days.progress.notna() & days.d_predicted_age.notna()]
    d = d[d.groupby("unit").day.transform("size") > 1]
    if len(d) > 3:
        x, y = _within(d.d_predicted_age, d.unit), _within(d.progress, d.unit)
        null = []
        for _ in range(n_perm):
            order = rng.permutation(len(d))
            order = order[np.argsort(d.unit.to_numpy()[order], kind="stable")]  # shuffled within syllable
            null.append(np.corrcoef(x[np.argsort(d.unit.to_numpy(), kind="stable")], y[order])[0, 1])
        c = np.corrcoef(x, y)[0, 1]
        out["across_days"] = {"corr": float(c), "p": float((1 + np.sum(np.abs(null) >= abs(c) - 1e-12)) / (1 + n_perm)),
                              "n_days": len(d), "n_syllables": int(d.unit.nunique())}
    r = renditions.merge(days[["bird", "syllable", "day", "in_direction"]], on=["bird", "syllable", "day"])
    r = r[~r.in_direction & r.projection.notna() & r.predicted_age.notna()]
    per_bird = {}
    for bird, b in r.groupby("bird"):
        half_day = b.syllable + "_" + b.day.astype(str) + b.part
        per_bird[bird] = float(np.corrcoef(_within(b.predicted_age, half_day), _within(b.projection, half_day))[0, 1])
    if per_bird:
        v = np.array(list(per_bird.values()))
        out["across_renditions"] = {"corr_per_bird": per_bird, "mean": float(v.mean()), "p_sign_flip": sign_flip(v)}
    return out


def compare(days):
    """saline vs muscimol: per syllable, and tested across birds"""
    pairs = days[days.role.isin(["saline", "muscimol"])].pivot(index=["bird", "syllable"], columns="role", values=list(MEASURES))
    rows = []
    for m in MEASURES:
        if not {(m, "saline"), (m, "muscimol")} <= set(pairs.columns):
            continue
        p = pairs[m].astype(float).dropna()
        if p.empty:
            continue
        birds = p.groupby("bird").mean()
        d = birds.muscimol - birds.saline
        rows.append({"measure": m, "saline": birds.saline.mean(), "muscimol": birds.muscimol.mean(), "difference": d.mean(),
                     "birds_lower": int((d < 0).sum()), "birds_higher": int((d > 0).sum()), "n_birds": len(d),
                     "syllables_lower": int((p.muscimol < p.saline).sum()), "n_syllables": len(p), "p": sign_flip(d),
                     "smallest_possible_p": 2.0 ** (1 - len(d))})
    return pd.DataFrame(rows)


def analyze(save_dir, n_perm=2000, seed=0):
    renditions, X = _load(save_dir)
    analyze_trajectories(renditions, X, os.path.join(save_dir, "results"), n_perm, seed)


def analyze_trajectories(renditions, X, out_dir, n_perm=2000, seed=0):
    """see the top of this file. renditions: as from `select`, plus loudness; X: renditions x (omega, gamma) x time"""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    renditions, results = renditions.reset_index(drop=True), {"days": [], "times": [], "recovery": []}
    renditions["projection"] = np.nan
    for (bird, syllable), r in renditions.groupby(["bird", "syllable"]):
        *tables, projection = _analyze_syllable(r, X[r.index], n_perm, rng)
        renditions.loc[r.index, "projection"] = projection
        for k, t in zip(results, tables):
            results[k].append(t.assign(bird=bird, syllable=syllable, unit=f"{bird} {syllable}"))
    days, times, recovery = (pd.concat(v, ignore_index=True) for v in results.values())
    comparison = compare(days)
    summary = {"n_perm": n_perm, "agreement_with_predicted_age": _agreement(days, renditions, n_perm, rng)}
    if len(recovery):
        by_bird = recovery.groupby(["changed_on", "days_later", "bird"]).remaining.mean()
        summary["remaining_mean_over_birds"] = {f"{k[0]}, {k[1]} day(s) later": {"mean": float(v.mean()), "n_birds": len(v)}
                                                for k, v in by_bird.groupby(level=[0, 1])}
    days.to_csv(os.path.join(out_dir, "days.csv"), index=False)
    times.to_csv(os.path.join(out_dir, "within_syllable.csv"), index=False)
    recovery.to_csv(os.path.join(out_dir, "recovery.csv"), index=False)
    comparison.to_csv(os.path.join(out_dir, "saline_vs_muscimol.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    shown = ["unit", "day", "role", "d_predicted_age", "change", "change_p", "progress", "files_first", "files_last"]
    print(days[days.role.isin(["saline", "muscimol"])][shown].round(3).to_string(index=False))
    print(comparison.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))
    _plot_pairs(days, comparison, os.path.join(out_dir, "saline_vs_muscimol.svg"))
    _plot_within(times, os.path.join(out_dir, "within_syllable.svg"))
    _plot_days(days, os.path.join(out_dir, "by_day.svg"))


# ---- a break on the muscimol day?

JUMPS = {"jump": "main", "jump_first": "secondary", "jump_last": "secondary", "jump_omega": "secondary", "jump_gamma": "secondary",
         "variability": "secondary", "duration_jump_ms": "other explanation", "loudness_jump_db": "other explanation"}
KINDS = {("before", "saline"): "into saline", ("saline", "muscimol"): "into muscimol", ("muscimol", "after"): "out of muscimol"}


def _syllable_jumps(r, X):
    """one row for each pair of consecutive days of one syllable"""
    r = r.reset_index(drop=True)
    parts = r.groupby(["day", "part"]).indices
    within = np.mean([X[i].var(0, ddof=1).mean(1) for i in parts.values()], axis=0)
    Z = X / np.sqrt(within)[None, :, None]
    means = {k: _Mean(Z[i], r.file.to_numpy()[i]) for k, i in parts.items()}
    spread = {k: np.sqrt(Z[i].var(0, ddof=1).mean()) for k, i in parts.items()}
    r = r.assign(duration=1000 * (r.offset - r.onset))
    role, sound = r.groupby("day").role.first(), r.groupby(["day", "part"])[["duration", "loudness"]].mean()
    rows = []
    for d in sorted(role.index):
        if not all((day, part) in parts for day in (d - 1, d) for part in ("first", "last")):
            continue
        pairs = {part: (means[d - 1, part], means[d, part]) for part in ("first", "last")}

        def size(which=("first", "last"), latent=slice(None)):
            each = [_size(*pairs[p], latent) for p in which]
            return _root(np.mean(np.sign(each) * np.square(each)))

        moved = (sound.loc[d] - sound.loc[d - 1]).abs().mean()
        rows.append({"day": d, "role": role[d], "kind": KINDS.get((role[d - 1], role[d]), "other"), "jump": size(),
                     "jump_first": size(["first"]), "jump_last": size(["last"]), "jump_omega": size(latent=0), "jump_gamma": size(latent=1),
                     "variability": np.mean([spread[d, p] for p in pairs]), "duration_jump_ms": moved.duration, "loudness_jump_db": moved.loudness})
    return pd.DataFrame(rows)


def jump_tests(jumps):
    rows = []
    for m, status in JUMPS.items():
        p = jumps[jumps.kind.isin(["into saline", "into muscimol"])].pivot(index=["bird", "syllable"], columns="kind", values=m)
        p = p.reindex(columns=["into saline", "into muscimol"]).dropna()
        if p.empty:
            continue
        birds = p.groupby("bird").mean()
        d = birds["into muscimol"] - birds["into saline"]
        rows.append({"measure": m, "status": status, "saline": birds["into saline"].mean(), "muscimol": birds["into muscimol"].mean(),
                     "difference": d.mean(), "birds_higher": int((d > 0).sum()), "n_birds": len(d),
                     "syllables_higher": int((p["into muscimol"] > p["into saline"]).sum()), "n_syllables": len(p), "p": sign_flip(d),
                     "smallest_possible_p": 2.0 ** (1 - len(d))})
    return pd.DataFrame(rows)


def jump(save_dir):
    """see 'Jump' at the top of this file. No GPU, needs `embed` to have run"""
    jump_trajectories(*_load(save_dir), os.path.join(save_dir, "results"))


def jump_trajectories(renditions, X, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    renditions = renditions.reset_index(drop=True)
    jumps = pd.concat([_syllable_jumps(r, X[r.index]).assign(bird=b, syllable=s) for (b, s), r in renditions.groupby(["bird", "syllable"])],
                      ignore_index=True)
    tests = jump_tests(jumps)
    assert len(tests), "no syllable has the day before saline, saline and muscimol"
    jumps.to_csv(os.path.join(out_dir, "jumps.csv"), index=False)
    tests.to_csv(os.path.join(out_dir, "jump_tests.csv"), index=False)
    print(jumps.pivot_table(index=["bird", "syllable"], columns="kind", values="jump").reindex(
        columns=["into saline", "into muscimol", "out of muscimol", "other"]).round(2).to_string())
    print("\n" + tests.round(3).to_string(index=False))
    _plot_jumps(jumps, tests, os.path.join(out_dir, "jump.svg"))


# ---- figures

LABELS = {"d_predicted_age": "Change in predicted\nage (days)", "change": r"Size of change in $\omega, \gamma$" + "\n(SD)",
          "progress": r"$\omega, \gamma$ along learning" + "\ndirection (SD)"}


def _save(fig, path):
    fig.savefig(path, transparent=True, bbox_inches="tight")
    plt.close(fig)


def _plot_pairs(days, comparison, path):
    """one line per bird (syllables averaged), one dot per syllable"""
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    pairs = days[days.role.isin(["saline", "muscimol"])]
    for ax, (m, label) in zip(axs, LABELS.items()):
        t = pairs.pivot(index=["bird", "syllable"], columns="role", values=m)
        t = t.dropna() if {"saline", "muscimol"} <= set(t.columns) else t.iloc[:0]
        if len(t):
            ends = t.groupby("bird").mean()
            for bird, b in ends.iterrows():
                ax.plot([0, 1], [b.saline, b.muscimol], color=OTHER, lw=2, zorder=1)
            for x, k, c in ((0, "saline", SALINE), (1, "muscimol", MUSCIMOL)):
                ax.scatter(np.full(len(t), x), t[k], s=36, color=c, edgecolor="white", lw=1, zorder=2)
            low, high = ax.get_ylim()
            y, gap = -np.inf, 0.07 * (high - low)
            for bird, v in ends.muscimol.sort_values().items():  # names next to the lines' ends, moved apart if needed
                y = max(v, y + gap)
                ax.text(1.1, y, bird, va="center", fontsize=8, color=INK)
            p = comparison.set_index("measure").p[m]
            format_axis(ax, title=f"p = {p:.3g}, {len(ends)} birds")
        ax.axhline(0, color=OTHER, lw=0.8, ls=":", zorder=0)
        ax.set_xticks([0, 1], ["Saline", "Muscimol"])
        ax.set_xlim(-0.3, 1.6)
        ax.set_ylabel(label)
    _save(fig, path)


def _plot_within(times, path):
    units = sorted(times.unit.unique())
    fig, axs = plt.subplots(len(units), 2, figsize=(9, 1.7 * len(units) + 0.6), sharex=True, squeeze=False, layout="constrained")
    for row, unit in zip(axs, units):
        for ax, latent in zip(row, LATENTS):
            ax.axhline(0, color=OTHER, lw=0.8, ls=":")
            for k, (role, color) in enumerate((("saline", SALINE), ("muscimol", MUSCIMOL))):
                t = times[(times.unit == unit) & (times.latent == latent) & (times.role == role)]
                if t.empty:
                    continue
                ax.plot(t.time, t.difference, color=color, lw=2, label=role.capitalize())
                ax.fill_between(t.time, t.difference - t.se, t.difference + t.se, color=color, alpha=0.2, lw=0)
                sig = np.where(t.p < 0.05, 1.0, np.nan)
                ax.plot(t.time, sig * (1.02 + 0.05 * k), color=color, lw=3, transform=ax.get_xaxis_transform(), clip_on=False,
                        solid_capstyle="butt")
            format_axis(ax, ylabel=f"{unit}\n(SD)" if latent == "omega" else "")
            ax.set_xlim(0, 1)
    for ax, latent in zip(axs[0], LATENTS):
        ax.set_title(rf"Last 50 $-$ first 50: $\{latent}$", pad=14)
    for ax in axs[-1]:
        ax.set_xlabel("Time in syllable (fraction)")
    handles, names = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, ncols=2, loc="outside upper right", fontsize=9)
    _save(fig, path)


def _plot_days(days, path):
    birds = sorted(days.bird.unique())
    fig, axs = plt.subplots(3, len(birds), figsize=(2.4 * len(birds) + 1, 6.5), sharey="row", sharex="col", squeeze=False,
                            layout="constrained")
    colors = {"saline": SALINE, "muscimol": MUSCIMOL}
    for col, bird in zip(axs.T, birds):
        for ax, (m, label) in zip(col, LABELS.items()):
            ax.axhline(0, color=OTHER, lw=0.8, ls=":")
            for (syllable, d), style in zip(days[days.bird == bird].groupby("syllable"), ("-", "--", "-.", ":")):
                if m == "progress":
                    d = d[~d.in_direction]
                ax.plot(d.day, d[m], style, color=OTHER, lw=1.5, zorder=1, label=f"Syllable {syllable}")
                for role in ("other", "saline", "muscimol"):
                    k = d[~d.role.isin(list(colors))] if role == "other" else d[d.role == role]
                    ax.scatter(k.day, k[m], s=40, color=colors.get(role, INK), edgecolor="white", lw=1, zorder=2)
            format_axis(ax, ylabel=label if ax is axs[list(LABELS).index(m), 0] else "")
        col[0].set_title(bird)
        col[0].legend(frameon=False, fontsize=7)
        col[-1].set_xlabel("Age (dph)")
        col[-1].xaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=5))
    handles = [plt.Line2D([], [], ls="", marker="o", color=c, label=n) for n, c in
               (("Saline", SALINE), ("Muscimol", MUSCIMOL), ("Other days", INK))]
    fig.legend(handles=handles, frameon=False, ncols=3, loc="outside upper right", fontsize=9)
    _save(fig, path)


@plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
def _plot_jumps(jumps, tests, path):
    """the main comparison and variability (line: bird, dot: syllable), and all jumps around the muscimol day"""
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained", width_ratios=[1, 1.4, 1])
    kinds = ["into saline", "into muscimol"]
    for ax, m, label in ((axs[0], "jump", "Difference from the day before (SD)"), (axs[2], "variability", "SD between renditions")):
        t = jumps[jumps.kind.isin(kinds)].pivot(index=["bird", "syllable"], columns="kind", values=m).dropna()
        for bird, b in t.groupby("bird").mean().iterrows():
            ax.plot([0, 1], b[kinds], color=OTHER, lw=2, zorder=1)
        for x, k, c in zip((0, 1), kinds, (SALINE, MUSCIMOL)):
            ax.scatter(np.full(len(t), x), t[k], s=36, color=c, edgecolor="white", lw=1, zorder=2)
        w = tests.set_index("measure").loc[m]
        ax.set_xticks([0, 1], ["Saline", "Muscimol"])
        ax.set_xlim(-0.4, 1.4)
        format_axis(ax, title=f"Higher in {w.birds_higher} of {w.n_birds} birds, p = {w.p:.3g}", ylabel=label)
    axs[0].axhline(0, color=OTHER, lw=0.8, ls=":", zorder=0)
    for (bird, _), g in jumps.groupby(["bird", "syllable"]):
        x = g.day - MUSCIMOL_DAY[bird]
        axs[1].plot(x, g.jump, color=OTHER, lw=1.2, zorder=1)
        axs[1].scatter(x, g.jump, s=26, color=[{"saline": SALINE, "muscimol": MUSCIMOL}.get(k, OTHER) for k in g.role], edgecolor="white", lw=0.8, zorder=2)
    axs[1].axhline(0, color=OTHER, lw=0.8, ls=":", zorder=0)
    axs[1].xaxis.get_major_locator().set_params(integer=True)
    format_axis(axs[1], title="Each line: one syllable", xlabel="Day (0: muscimol)", ylabel="Difference from the day before (SD)")
    _save(fig, path)


def run(data_dir, save_dir, model_prefix, n=50, device="cuda", n_perm=2000):
    select(data_dir, save_dir, n=n)
    embed(save_dir, model_prefix, device=device)
    analyze(save_dir, n_perm=n_perm)


if __name__ == "__main__":
    fire.Fire({"select": select, "embed": embed, "analyze": analyze, "jump": jump, "run": run})

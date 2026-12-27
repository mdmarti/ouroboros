"""
Which individual or group made a call? Decoding from calls of different lengths, holding out whole recording days or sessions.
Shared by gerbil_decoding.py (families) and marmoset_decoding.py (individuals), whose docstrings describe the analysis.

    embed_calls, baseline_features    calls -> trajectories on 1 ms frames; acoustic features and spectrogram images
    call_features                     trajectories of any length -> the same number of features for every call
    evaluate, save_results            cross-validated decoding with permutation tests and intervals; tables and figures

Here a "label" is what is decoded (family, individual) and a "group" is what is held out, permuted and resampled as a
whole (day, session). Each group belongs to one label.
"""

import gc
import os
import pickle
from itertools import combinations
from math import factorial, prod

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from analysis_scripts.common import format_axis, load_best_model, plt, resolve_model_path
from data.load_data import _read_wav, _to_float
from utils import deriv_approx_dy

FRAME_S = 0.001  # spacing of the trajectories' frames
WIN_S = 0.004  # width of the (hann) window each frame averages over, for omega, gamma, weights and pitch alike
MOD_WIN = 24  # frames per modulation spectrum window
MAX_BANDS = 12  # modulation spectra with more frequencies than this are pooled into about this many bands
REPRESENTATIONS = ("ouro", "omega", "gamma", "weights", "pitch", "acoustic", "spec", "umap", "ouro_resid",
                   "gamma_resid", "weights_resid", "background", "duration", "loudness")


# ------------------------------------------------------------------ trajectories


def background_next_to(on, off, onsets, offsets, file_len, margin=0.02, min_len=0.05):
    """
    a piece of background next to a call, `margin` s away from any call: as long as the call, or as long as fits if that is
    at least `min_len`. From the side with more room (before the call, if both have enough). NaNs if there is none
    """
    dur = off - on
    before, after = offsets[offsets <= on], onsets[onsets >= off]
    gap_start = before.max() if len(before) else 0.0
    gap_end = after.min() if len(after) else file_len
    room_before, room_after = min(on - gap_start - 2 * margin, dur), min(gap_end - off - 2 * margin, dur)
    if max(room_before, room_after) < min(min_len, dur):
        return np.nan, np.nan
    if room_before >= room_after:
        return on - margin - room_before, on - margin
    return off + margin, off + margin + room_after


def pitch_ridge(audio, centers, sr, min_freq, max_freq, max_jump_hz=2500.0, penalty=0.8):
    """
    dominant frequency (Hz), power, and log spectral flatness (0 for white noise, very negative for a pure tone) around
    each sample in `centers`. The frequency is the path through the spectrogram that
    maximizes summed log power minus `penalty` per kHz jumped between frames (Viterbi), refined between bins
    """
    win = int(round(WIN_S * sr))
    padded = np.pad(audio, win // 2, mode="reflect")
    frames = padded[np.asarray(centers)[:, None] + np.arange(win)]
    nfft = 2 ** int(np.ceil(np.log2(win)) + 1)
    power = np.abs(np.fft.rfft((frames - frames.mean(1, keepdims=True)) * np.hanning(win), nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    band = np.flatnonzero((freqs >= min_freq) & (freqs <= max_freq))
    logp = np.log(power[:, band] + 1e-20)
    df = freqs[1]
    jumps = np.arange(-int(max_jump_hz // df), int(max_jump_hz // df) + 1)
    T, B = logp.shape
    from_bin = np.arange(B)[:, None] + jumps
    outside = (from_bin < 0) | (from_bin >= B)
    from_bin = from_bin.clip(0, B - 1)
    cost = np.where(outside, np.inf, penalty * np.abs(jumps) * df / 1000)
    score, back = logp[0], np.zeros((T, B), dtype=int)
    for t in range(1, T):
        cand = score[from_bin] - cost
        best = cand.argmax(1)
        back[t] = from_bin[np.arange(B), best]
        score = cand[np.arange(B), best] + logp[t]
    path = np.empty(T, dtype=int)
    path[-1] = score.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    # parabolic interpolation around the peak bin
    inner = path.clip(1, B - 2)
    lo, mid, hi = (logp[np.arange(T), inner + d] for d in (-1, 0, 1))
    curve = lo - 2 * mid + hi
    shift = np.where(curve < 0, 0.5 * (lo - hi) / np.where(curve < 0, curve, -1), 0).clip(-0.5, 0.5)
    pitch = freqs[band[path]] + np.where(inner == path, shift, 0) * df
    total = power[:, band].sum(1)
    return pitch, total, logp.mean(1) - np.log(total / B + 1e-20)


def frame_average(x, centers, sr):
    """hann-weighted average of each column of x (L x C tensor) around evenly spaced samples `centers`"""
    win = int(round(WIN_S * sr))
    kernel = torch.hann_window(win, periodic=False, device=x.device)
    hop = int(centers[1] - centers[0])
    padded = F.pad(x.T[:, None], (win // 2, win // 2), mode="replicate")
    padded = padded[..., centers[0] : centers[-1] + win]
    return F.conv1d(padded, (kernel / kernel.sum())[None, None], stride=hop)[:, 0].T.cpu().numpy()


def _trajectories(model, audio, onset, offset, sr, context, max_len_t):
    """omega (Hz), gamma and the nonlinearity's weights on the frames of one segment; also its audio and frame centers"""
    start, stop = max(0, int(round((onset - context) * sr))), int(round((offset + context) * sr))
    x = _to_float(audio[start:stop])
    hop = int(round(FRAME_S * sr))
    first = int(round(onset * sr)) - start
    n = min(int((offset - onset) * sr), len(x) - first) // hop
    centers = first + hop // 2 + hop * np.arange(n)
    dx = deriv_approx_dy(x[None, :, None])
    x_t, dx_t = (torch.from_numpy(v).to(model.device).to(torch.float32) for v in (x[None, :, None], dx))
    with torch.no_grad():
        omega, gamma, _, weights, _ = model.get_funcs(x_t, dx_t, 1 / sr, smoothing=False, max_len_t=max_len_t)
        funcs = torch.cat([omega[0], gamma[0], weights[0].flatten(1)], dim=1)
        funcs = frame_average(funcs, centers, sr)
    out = {"omega": funcs[:, 0] / (2 * np.pi * model.tau), "gamma": funcs[:, 1], "weights": funcs[:, 2:]}
    out["tau"] = model.tau
    segment = x[first : first + n * hop]
    out["rms"], out["peak"] = float(segment.std()), float(np.abs(segment).max())
    return out, x, centers


def embed_calls(calls, save_dir, model_path, min_freq, max_freq, voiced_db=25.0, context=0.05, max_len_t=1.0, device="cuda"):
    """
    trajectories of every call and its background -> save_dir/frames/<chunk>.pkl, one file per value of calls.chunk.
    Finished files are not redone.

    calls: columns chunk, audio_file, onset, offset, background_file, bg_onset, bg_offset
    model_path: a trained model: the folder from `model_cv_lambdas`, or a single model's folder
    voiced_db: frames this far below the loudest frame of the call are treated as silence and left out
    context: audio (s) given to the model on both sides of a segment, and then discarded
    """
    frame_dir = os.path.join(save_dir, "frames")
    os.makedirs(frame_dir, exist_ok=True)
    model, _ = load_best_model(resolve_model_path(model_path), device=device)
    for chunk, rows in tqdm(calls.groupby("chunk"), desc="embedding"):
        out_path = os.path.join(frame_dir, chunk + ".pkl")
        if os.path.isfile(out_path):
            continue
        out = {"calls": [], "background": []}
        for r in rows.itertuples():
            sr, audio = _read_wav(r.audio_file)
            traj, x, centers = _trajectories(model, audio, r.onset, r.offset, sr, context, max_len_t)
            traj["pitch"], traj["power"], traj["flatness"] = pitch_ridge(x, centers, sr, min_freq, min(max_freq, 0.48 * sr))
            traj["voiced"] = traj["power"] > traj["power"].max() * 10 ** (-voiced_db / 10)
            out["calls"].append(traj)
            bg = None
            if not np.isnan(r.bg_onset):
                sr_bg, audio_bg = _read_wav(r.background_file)
                assert sr_bg == sr, f"{r.background_file}: sampling rate differs from {r.audio_file}"
                bg = _trajectories(model, audio_bg, r.bg_onset, r.bg_offset, sr, context, max_len_t)[0]
            out["background"].append(bg)
        with open(out_path + ".tmp", "wb") as f:  # so that an interrupted run leaves no partial file behind
            pickle.dump(out, f)
        os.replace(out_path + ".tmp", out_path)
        gc.collect()


def load_frames(calls, save_dir):
    """what `embed_calls` saved: a list of call trajectories and a list of background trajectories (or None), in the order of `calls`"""
    trajs, bgs = {}, {}
    for chunk, rows in calls.groupby("chunk"):
        with open(os.path.join(save_dir, "frames", chunk + ".pkl"), "rb") as f:
            d = pickle.load(f)
        assert len(d["calls"]) == len(rows), f"frames/{chunk}.pkl does not match calls.csv; delete it and rerun `embed`"
        trajs.update(zip(rows.index, d["calls"]))
        bgs.update(zip(rows.index, d["background"]))
    return [trajs[i] for i in calls.index], [bgs[i] for i in calls.index]


def baseline_features(calls, min_freq, max_freq, fmax_yin, n_jobs=4):
    """SAT acoustic features, and spectrogram images (64 x 64, flattened) as wide as the longest call, of every call"""
    from comparisons.acoustic_features import features_from_audio
    from comparisons.vae import make_spectrogram, resolve_spec_params

    def load(rows):
        audio = []
        for r in rows.itertuples():
            sr, a = _read_wav(r.audio_file)
            audio.append(_to_float(a[int(round(r.onset * sr)) : int(round(r.offset * sr))]))
        return sr, audio

    sr, sample = load(calls.sample(min(200, len(calls)), random_state=0))  # one intensity range for all images
    spec_p = resolve_spec_params(sample, sr, {"min_freq": min_freq, "max_freq": max_freq, "mel": False,
                                             "max_dur": (calls.offset - calls.onset).max()}, tune_range=True)
    acoustic, spec = [], []
    chunks = [rows for _, rows in calls.groupby("chunk")]
    for rows in tqdm(chunks, desc="baseline features"):
        sr, audio = load(rows)
        acoustic.append(features_from_audio(audio, sr, method="sat", include_duration=False, n_jobs=n_jobs, n_fft=512,
                                            min_freq=min_freq, freq_range=min(0.96, 2 * max_freq / sr),
                                            fmax_yin=min(fmax_yin, 0.25 * sr))[0])
        images = np.stack([make_spectrogram(a, sr, spec_p) for a in audio])
        spec.append(images.reshape(len(images), 64, 2, 64, 2).mean((2, 4)).reshape(len(images), -1))
    position = pd.Series(np.arange(len(calls)), index=np.concatenate([rows.index for rows in chunks]))[calls.index]
    return {"acoustic": np.concatenate(acoustic)[position], "spec": np.concatenate(spec)[position].astype(np.float32)}


# ------------------------------------------------------------------ calls of any length -> fixed features


def _fill_silence(x, voiced):
    """x (T x C) from the first to the last voiced frame, with silent frames in between linearly interpolated"""
    t = np.flatnonzero(voiced)
    span = np.arange(t[0], t[-1] + 1)
    return np.stack([np.interp(span, t, c[t]) for c in x.T], axis=1)


def modulation_bands(window):
    """
    the frequency bands of a modulation spectrum from windows of `window` frames: first rfft bin of each band (and the
    end of the last one), and center frequencies (Hz). Log-spaced, so that long windows add resolution at low frequencies
    rather than many noisy features at high ones
    """
    n = window // 2
    edges = np.arange(1, n + 2) if n <= MAX_BANDS else np.unique(np.geomspace(1, n + 1, MAX_BANDS + 1).round().astype(int))
    bins = np.arange(n + 1) / (window * FRAME_S)
    return edges, np.array([bins[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])


def trajectory_features(x, voiced=None, spectrum=True, window=MOD_WIN):
    """
    mean of each trajectory in x (T or T x C) over voiced frames, and its log modulation power, averaged over
    half-overlapping windows of `window` frames: per band (1000 / window to 500 Hz) if `spectrum`, else in total.
    Every value is a time average, so its expectation does not depend on T.
    """
    x = x.reshape(len(x), -1)
    voiced = np.ones(len(x), dtype=bool) if voiced is None else voiced
    filled = _fill_silence(x, voiced)
    last = len(filled) - window
    starts = np.unique(np.append(np.arange(0, last + 1, window // 2), last))
    segs = filled[starts[:, None] + np.arange(window)]  # windows x window x C
    segs = (segs - segs.mean(1, keepdims=True)) * np.hanning(window)[None, :, None]
    power = np.abs(np.fft.rfft(segs, axis=1)[:, 1:]) ** 2
    if not spectrum:
        power = power.sum(1, keepdims=True)
    logp = np.log10(power + 1e-12)
    if spectrum:
        edges, _ = modulation_bands(window)
        logp = np.add.reduceat(logp, edges[:-1] - 1, axis=1) / np.diff(edges)[None, :, None]
    # mean of the log, not log of the mean: the latter is biased low when there are few windows, i.e. for short calls
    return np.concatenate([x[voiced].mean(0), logp.mean(0).ravel()])


def _log_omega(traj):
    return np.log(np.maximum(traj["omega"], 1.0))


def _ouro_features(traj, voiced=None, window=MOD_WIN):
    return np.concatenate([trajectory_features(x, voiced, window=window) for x in (_log_omega(traj), traj["gamma"])])


def _pitch_design(pitch, mu, sd):
    z = (np.log(pitch) - mu) / sd
    dz = np.gradient(z)
    return np.stack([np.ones_like(z), z, z**2, z**3, dz, np.abs(dz)], axis=1)


def remove_pitch(trajs):
    """
    residuals of [log omega, gamma, weights] after a regression on the pitch contour, over the voiced frames of all
    calls. Returns a list of (T x C) residuals, and R^2 of the regression for each column
    """
    logp = np.concatenate([np.log(t["pitch"][t["voiced"]]) for t in trajs])
    mu, sd = logp.mean(), logp.std() + 1e-12

    def parts(t):
        y = np.column_stack([_log_omega(t), t["gamma"], t["weights"]]).astype(np.float64)
        return _pitch_design(t["pitch"], mu, sd), y

    AtA = AtY = y_sum = y_sq = n = 0
    for t in trajs:  # summed call by call: all the weights at once would need a lot of memory
        A, Y = (m[t["voiced"]] for m in parts(t))
        AtA, AtY = AtA + A.T @ A, AtY + A.T @ Y
        y_sum, y_sq, n = y_sum + Y.sum(0), y_sq + (Y**2).sum(0), n + len(Y)
    beta = np.linalg.lstsq(AtA, AtY, rcond=None)[0]
    total = y_sq - y_sum**2 / n
    left = y_sq - (beta * AtY).sum(0)
    r2 = np.where(total > 1e-9 * y_sq, 1 - left / np.where(total > 0, total, 1), np.nan)
    return [(Y - A @ beta).astype(np.float32) for A, Y in map(parts, trajs)], r2


def _regress_out(X, P):
    """X minus its least squares prediction from P and P squared, over calls"""
    P = StandardScaler().fit_transform(P)
    A = np.column_stack([np.ones(len(P)), P, P**2])
    if len(A) < 5 * A.shape[1]:
        print(f"WARNING: only {len(A)} calls to regress out {A.shape[1]} pitch terms; the *_resid representations lose more "
              "than pitch, so their accuracies are too low")
    return X - A @ np.linalg.lstsq(A, X, rcond=None)[0]


def choose_window(lengths, labels, windows, min_share=0.9):
    """the longest of `windows` (frames) that at least `min_share` of every label's calls are long enough for, else the shortest"""
    for w in sorted(windows, reverse=True):
        if min(np.mean(lengths[labels == v] >= w) for v in np.unique(labels)) >= min_share:
            return w
    return min(windows)


def sound_length(traj):
    """frames from the first to the last voiced one"""
    return np.ptp(np.flatnonzero(traj["voiced"])) + 1


def call_features(calls, trajs, bgs, reps, n_dims, baselines=None, window=MOD_WIN, bg_windows=(MOD_WIN,), labels=None, seed=0):
    """
    a (calls x features) array for every representation in REPRESENTATIONS that `reps` needs; which calls have background
    (the rows of "background"); and R^2 of the pitch regression for omega and gamma
    baselines: the output of `baseline_features` for the same calls
    window, bg_windows: modulation window for calls, and the ones to choose from for background (needs `labels`, if several)
    """
    voiced = [t["voiced"] for t in trajs]

    def summarize(xs, spectrum=True):
        return np.stack([trajectory_features(x, v, spectrum, window) for x, v in zip(xs, voiced)])

    feats = {
        "omega": summarize([_log_omega(t) for t in trajs]),
        "gamma": summarize([t["gamma"] for t in trajs]),
        "pitch": summarize([np.log(t["pitch"]) for t in trajs]),
        "duration": np.log((calls.offset - calls.onset).to_numpy())[:, None],
        "loudness": np.log(np.array([[t["rms"], t["peak"]] for t in trajs]) + 1e-12),
    }
    feats["ouro"] = np.hstack([feats["omega"], feats["gamma"]])
    if "weights" in reps:
        feats["weights"] = summarize([t["weights"] for t in trajs], spectrum=False)
    resid, r2 = remove_pitch(trajs)
    feats["gamma_resid"] = summarize([r[:, 1] for r in resid])
    feats["ouro_resid"] = np.hstack([summarize([r[:, 0] for r in resid]), feats["gamma_resid"]])
    feats["weights_resid"] = summarize([r[:, 2:] for r in resid], spectrum=False)
    for r in ("ouro_resid", "gamma_resid", "weights_resid"):
        feats[r] = _regress_out(feats[r], feats["pitch"])
    if baselines is not None:
        feats["acoustic"], feats["spec"] = baselines["acoustic"], baselines["spec"]
        if "umap" in reps:
            from analysis_scripts.baselines import embed_umap, fit_umap
            feats["umap"] = embed_umap(feats["spec"], fit_umap(feats["spec"], n_dims, seed=seed))

    lengths = np.array([0 if b is None else len(b["omega"]) for b in bgs])
    has_bg = lengths >= min(bg_windows)
    if has_bg.any():
        bg_window = choose_window(lengths[has_bg], np.asarray(labels)[has_bg], bg_windows) if len(bg_windows) > 1 else bg_windows[0]
        has_bg = lengths >= bg_window
        feats["background"] = np.stack([_ouro_features(b, window=bg_window) for b, h in zip(bgs, has_bg) if h])
        ratio = np.median([b["rms"] / t["rms"] for b, t, h in zip(bgs, trajs, has_bg) if h])
        print(f"background: {has_bg.sum()} pieces, median RMS {20 * np.log10(ratio + 1e-12):.0f} dB relative to the calls")
        if ratio < 1e-4:
            print("WARNING: the background is (almost) digital silence, so decoding from it says little about the recording "
                  "setup. Rerun `embed` in a new --save-dir with the background taken from the audio before denoising")
    return feats, has_bg, r2[:2]


def parse_representations(representations):
    reps = representations if representations else REPRESENTATIONS
    reps = [r.strip() for r in reps.split(",")] if isinstance(reps, str) else list(reps)
    assert set(reps) <= set(REPRESENTATIONS), f"--representations must be among {REPRESENTATIONS}"
    return reps


def _reduce(X, n_dims):
    """imputed, z-scored, and reduced to `n_dims` principal components if it has more columns than that"""
    X = np.where(np.isfinite(X), X, np.nan)
    X = X[:, np.isfinite(X).any(0)]
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    X = X[:, X.std(0) > 1e-12]
    if X.shape[1] == 0:
        return np.zeros((len(X), 1))
    X = StandardScaler().fit_transform(X)
    if X.shape[1] <= n_dims:
        return X
    return PCA(n_dims, svd_solver="randomized", random_state=0).fit_transform(X)


# ------------------------------------------------------------------ decoding with whole groups held out


def _group_folds(label, n_folds, rng):
    """fold of each group, so that every fold holds out at least one group of every label"""
    fold = np.empty(len(label), dtype=int)
    # in order of appearance rather than by value, so that swapping the names of two labels changes nothing
    for f in label[np.sort(np.unique(label, return_index=True)[1])]:
        members = rng.permutation(np.flatnonzero(label == f))
        fold[members] = np.arange(len(members)) % n_folds
    return fold


def decode_groups(X, group, label, n_folds, n_repeats, seed):
    """
    cross-validated decoding of label from X, holding out groups. `group`: group index of each call; `label`: label
    index of each group. Returns, averaged over `n_repeats` assignments of groups to folds: for each group, the
    fraction of its calls assigned to every label (groups x labels), and the fraction of repeats in which the group
    as a whole (summed log probabilities) was assigned to its own label
    """
    rng = np.random.default_rng(seed)
    n_groups, n_labels = len(label), label.max() + 1
    calls_in = np.bincount(group, minlength=n_groups)
    assigned, voted = np.zeros((n_groups, n_labels)), np.zeros(n_groups)
    for _ in range(n_repeats):
        fold = _group_folds(label, n_folds, rng)
        for k in range(n_folds):
            test = fold[group] == k
            groups_in = np.bincount(label[fold != k], minlength=n_labels)
            w = 1.0 / (calls_in[group] * groups_in[label[group]].clip(1))
            w = w[~test] / w[~test].mean()
            scaler = StandardScaler().fit(X[~test], sample_weight=w)
            clf = LogisticRegression(max_iter=1000).fit(scaler.transform(X[~test]), label[group[~test]], w)
            logp = clf.predict_log_proba(scaler.transform(X[test]))
            np.add.at(assigned, (group[test], logp.argmax(1)), 1.0 / calls_in[group[test]])
            summed = np.zeros((n_groups, n_labels))
            np.add.at(summed, group[test], logp)
            held = np.flatnonzero(fold == k)
            voted[held] += summed[held].argmax(1) == label[held]
    return assigned / n_repeats, voted / n_repeats


def _by_label(per_group, label):
    return np.array([per_group[label == f].mean() for f in range(label.max() + 1)])


def accuracy(assigned, label):
    """mean over labels, of the mean over their groups, of the fraction of calls decoded correctly"""
    return _by_label(assigned[np.arange(len(label)), label], label).mean()


def _labelings(sizes, members):
    """every distinct way of giving label 0 sizes[0] of the members, label 1 sizes[1], ..."""
    if len(sizes) == 1:
        yield {m: 0 for m in members}
        return
    for chosen in combinations(members, sizes[0]):
        rest = [m for m in members if m not in chosen]
        for sub in _labelings(sizes[1:], rest):
            yield {**{m: 0 for m in chosen}, **{m: f + 1 for m, f in sub.items()}}


def permutation_test(X, group, label, observed, n_folds, n_repeats, n_perm, seed, n_jobs):
    """
    p value of the accuracy, permuting labels across groups: exact, if there are at most `n_perm` distinct
    labelings. Returns p, the smallest p possible with these groups, and the null accuracies
    """
    sizes = np.bincount(label)
    n_labelings = factorial(len(label)) // prod(factorial(int(s)) for s in sizes)
    # swapping the names of two labels with equally many groups gives the same decoding problem
    same = prod(factorial(int(c)) for c in np.unique(sizes, return_counts=True)[1])
    exact = n_labelings <= n_perm
    if exact:
        perms = [np.array([given[m] for m in range(len(label))]) for given in _labelings(list(sizes), list(range(len(label))))]
    else:
        rng = np.random.default_rng(seed + 1)
        perms = [rng.permutation(label) for _ in range(n_perm)]
    null = np.array(Parallel(n_jobs=n_jobs)(
        delayed(lambda lab: accuracy(decode_groups(X, group, lab, n_folds, n_repeats, seed)[0], lab))(lab) for lab in perms))
    hits = np.sum(null >= observed - 1e-9)
    p = hits / len(null) if exact else (1 + hits) / (1 + len(null))
    return float(p), max(same / n_labelings, 0 if exact else 1 / (1 + n_perm)), null


def _bootstrap(per_group, label, n_boot, seed):
    """label accuracies (n_boot x labels) with groups resampled within labels; same resamples for the same seed"""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, label.max() + 1))
    for f in range(label.max() + 1):
        members = np.flatnonzero(label == f)
        out[:, f] = per_group[rng.choice(members, (n_boot, len(members)))].mean(1)
    return out


def evaluate(feats, has_bg, labels, groups, reps, unit, n_dims=10, max_folds=5, n_repeats=5, n_perm=500, n_boot=2000, seed=0,
             n_jobs=4):
    """
    decodes `labels` from every representation in `reps`, holding out `groups`, with intervals, permutation tests and the paired
    difference to "ouro".
    labels, groups: of each call. A group belongs to one label; groups of different labels may share a name
    unit: what a group is ("day", "session"), for column names and messages
    Returns a table with one row per representation, and dictionaries of the accuracy of each group, the null
    accuracies, and the confusion matrices
    """
    names_of_labels = sorted(set(labels))
    group_name = np.array([f"{a}|{b}" for a, b in zip(labels, groups)])
    chance = 1 / len(names_of_labels)
    rows, per_group, nulls, confusions = [], {}, {}, {}
    for rep in reps:
        if rep not in feats:
            print(f"{rep:14s} skipped: no data")
            continue
        subset = has_bg if rep == "background" else np.ones(len(labels), dtype=bool)
        names, group = np.unique(group_name[subset], return_inverse=True)
        label = np.array([names_of_labels.index(n.split("|")[0]) for n in names])
        counts = np.bincount(label, minlength=len(names_of_labels))
        if counts.min() < 2:
            print(f"{rep:14s} skipped: {names_of_labels[counts.argmin()]} has fewer than 2 {unit}s with data")
            continue
        n_folds = min(max_folds, counts.min())
        X = _reduce(feats[rep], n_dims)
        assigned, voted = decode_groups(X, group, label, n_folds, n_repeats, seed)
        acc = accuracy(assigned, label)
        correct = assigned[np.arange(len(label)), label]
        p, p_min, null = permutation_test(X, group, label, acc, n_folds, n_repeats, n_perm, seed, n_jobs)
        boot = _bootstrap(correct, label, n_boot, seed)
        per_group[rep], nulls[rep] = pd.Series(correct, index=names), null
        confusions[rep] = np.stack([assigned[label == v].mean(0) for v in range(len(names_of_labels))])
        lo, hi = np.percentile(boot.mean(1), [2.5, 97.5])
        row = {"representation": rep, "accuracy": acc, "ci_low": lo, "ci_high": hi, "p": p, "smallest_possible_p": p_min,
               "chance": chance, "null_mean": null.mean(), "null_95": np.percentile(null, 95),
               f"{unit}_accuracy": _by_label(voted, label).mean(), "n_dims": X.shape[1], "n_calls": len(X),
               f"n_{unit}s": len(names), "n_folds": n_folds}
        for v, name in enumerate(names_of_labels):
            row |= {f"{name}_accuracy": _by_label(correct, label)[v], f"{name}_ci_low": np.percentile(boot[:, v], 2.5),
                    f"{name}_ci_high": np.percentile(boot[:, v], 97.5), f"{name}_{unit}s": int(counts[v])}
        if "ouro" in per_group and rep not in ("ouro", "background"):  # paired: the same groups resampled for both
            gain = per_group["ouro"].to_numpy() - correct
            diff = _bootstrap(gain, label, n_boot, seed).mean(1)
            row |= {"ouro_minus_this": _by_label(gain, label).mean(),
                    "diff_ci_low": np.percentile(diff, 2.5), "diff_ci_high": np.percentile(diff, 97.5)}
        rows.append(row)
        print(f"{rep:14s} accuracy {acc:.3f} [{lo:.3f}, {hi:.3f}]  chance {chance:.3f}  p {p:.4f} "
              f"(smallest possible {p_min:.4f})  {n_folds} folds")
    return pd.DataFrame(rows), per_group, nulls, confusions


def save_results(out_dir, table, per_group, nulls, confusions, label_names, unit, what):
    """tables and figures of one `evaluate`. what: what is decoded, for the axis labels"""
    table.to_csv(os.path.join(out_dir, "decoding.csv"), index=False)
    pd.DataFrame(per_group).rename_axis(f"{what}|{unit}").to_csv(os.path.join(out_dir, f"accuracy_per_{unit}.csv"))
    np.savez(os.path.join(out_dir, "null_accuracies.npz"), **nulls)

    fig, ax = plt.subplots(figsize=(max(5, 0.8 * len(table)), 4))
    x = np.arange(len(table))
    ax.bar(x, table.accuracy, color="tab:blue", width=0.7)
    ax.errorbar(x, table.accuracy, yerr=[(table.accuracy - table.ci_low).clip(0), (table.ci_high - table.accuracy).clip(0)], fmt="none",
                color="k", capsize=3)
    ax.plot(x, table.null_95, "r_", markersize=20, label="95th percentile, permuted labels")
    ax.axhline(1 / len(label_names), color="k", ls="--", lw=1, label="chance")
    ax.set_xticks(x)
    ax.set_xticklabels(table.representation, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    format_axis(ax, ylabel=f"{what.capitalize()} accuracy, held-out {unit}s")
    fig.savefig(os.path.join(out_dir, "decoding.svg"), transparent=True, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, len(confusions), figsize=(3 * len(confusions), 3), squeeze=False)
    for ax, (rep, c) in zip(axs[0], confusions.items()):
        im = ax.imshow(c, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(label_names)), label_names)
        ax.set_yticks(range(len(label_names)), label_names)
        ax.set_title(rep)
    axs[0, 0].set_ylabel(what.capitalize())
    axs[0, 0].set_xlabel("Decoded as")
    fig.colorbar(im, ax=axs, label="Fraction of calls")
    fig.savefig(os.path.join(out_dir, "confusions.svg"), transparent=True, bbox_inches="tight")
    plt.close(fig)


def pitch_agreement(trajs, r2, plot_path):
    """how closely omega follows the independent pitch estimate"""
    corr, om, pi = [], [], []
    for t in trajs:
        o, p = _log_omega(t)[t["voiced"]], np.log(t["pitch"][t["voiced"]])
        if o.std() > 0 and p.std() > 0:
            corr.append(np.corrcoef(o, p)[0, 1])
        om.append(o)
        pi.append(p)
    om, pi = np.concatenate(om), np.concatenate(pi)
    out = {"within_call_corr_median": float(np.median(corr)),
           "within_call_corr_iqr": [float(v) for v in np.percentile(corr, [25, 75])],
           "all_frames_corr": float(np.corrcoef(om, pi)[0, 1]),
           "r2_omega_equals_pitch": float(1 - np.mean((om - pi) ** 2) / pi.var()),
           "median_abs_difference_percent": float(100 * np.median(np.abs(np.exp(om - pi) - 1))),
           "r2_of_pitch_regression": {"omega": float(r2[0]), "gamma": float(r2[1])}}
    fig, ax = plt.subplots(figsize=(5, 4))
    lims = np.exp(np.percentile(np.concatenate([om, pi]), [0.5, 99.5])) / 1000
    h = ax.hist2d(np.exp(pi) / 1000, np.exp(om) / 1000, bins=100, range=[lims, lims], cmin=1)
    ax.plot(lims, lims, "k--", lw=1)
    fig.colorbar(h[3], label="frames")
    format_axis(ax, xlabel="Pitch (kHz)", ylabel=r"$\omega / 2\pi\tau$ (kHz)")
    fig.savefig(plot_path, transparent=True, bbox_inches="tight")
    plt.close(fig)
    return out

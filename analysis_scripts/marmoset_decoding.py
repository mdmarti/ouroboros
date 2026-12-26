"""
Marmosets: do omega and gamma identify the animal that made a call, within a call type and in recording sessions the
decoder has never seen? And is that more than pitch, call length or the recording setup? (Plan item B5.)

    sessions   list the calls of every marmoset, with session, call type and a piece of background next to each
                                          -> SAVE/calls.csv, SAVE/sessions.csv (check these first: no GPU needed)
    embed      omega, gamma, the nonlinearity's weights and an independent pitch estimate, on 1 ms frames
                                          -> SAVE/frames/
    baselines  acoustic features and spectrogram images of the same calls      -> SAVE/baselines/
    decode     caller identity from every representation, for each call type   -> SAVE/decode/<call type>/, and all call
                                                                                  types in SAVE/decode/by_call_type.csv/.svg
    run        all of the above

    python -m analysis_scripts.marmoset_decoding run --marmo-dir DATA --model-path MODELS/marmos --save-dir SAVE

Expected data layout: DATA/<marmoset>/vocs/s*/wavfiles/ holds segment files `<tag>.txt` and
`double_denoised/<tag>_cleaned.wav`, where the final `_`-separated piece of <tag> is the call type.

Method
------
The same as for the gerbil families, and the same code (group_decoding.py); gerbil_decoding.py explains the
representations. In short:
    - calls are not warped, cropped or padded. A trajectory becomes its mean and its log modulation spectrum averaged over
      windows of a fixed size, so call length does not affect the expected value of any omega or gamma feature. Length is
      decoded separately (`duration`)
    - the window is chosen per call type: the longest of --windows-ms that at least 90% of every marmoset's calls are long
      enough for. 100 ms windows resolve modulation of 10 Hz and up, 24 ms windows of 42 Hz and up (trills are near 30 Hz)
    - whole sessions are held out; sessions count equally within a marmoset, and marmosets equally, so chance is
      1 / number of marmosets; p values permute marmosets across sessions; intervals resample sessions
    - `p_holm` corrects p for the number of call types, separately for each representation
    - `background` should be at chance. If it is not, sessions of one marmoset share a recording setup that is decodable

What replaced the previous version of this script (and notebooks/marmoset_plots.ipynb)
-------------------------------------------------------------------------------------
    - features were FFTs of the whole call, whose size and resolution depend on call length: identical noise in two lengths
      was told apart perfectly
    - calls were split at random, so calls of one session were in both train and test, and the null shuffled single calls
    - its `*_embeddings.pkl` cannot be reused: their omega and gamma were smoothed over 25 ms, which removes most of the
      modulation measured here
"""

import glob
import json
import os
import pickle

import fire
import numpy as np
import pandas as pd

from analysis_scripts.group_decoding import (
    background_next_to, baseline_features, call_features, choose_window, embed_calls, evaluate, load_frames,
    modulation_bands, parse_representations, pitch_agreement, save_results, sound_length,
)
from analysis_scripts.common import format_axis, plt
from data.load_data import _read_wav

AUDIO_ID = "_cleaned.wav"


def sessions(marmo_dir, save_dir, min_dur=0.03, max_dur=8.0, max_calls_per_session=100, margin=0.02,
             background_subdir="", background_audio_id=".wav", seed=0):
    """
    max_calls_per_session: per call type; a random sample is used if there are more
    margin: background stays this far (s) from any call
    background_subdir: take the background from wavfiles/<background_subdir>/<tag><background_audio_id> ("." for wavfiles/
        itself), e.g. the audio before denoising, instead of the denoised files
    """
    os.makedirs(save_dir, exist_ok=True)
    rows, no_segments = [], 0
    for wav_dir in sorted(glob.glob(os.path.join(marmo_dir, "[a-z]*", "vocs", "s*", "wavfiles"))):
        marmoset, _, session = os.path.relpath(wav_dir, marmo_dir).split(os.sep)[:3]
        for path in sorted(glob.glob(os.path.join(wav_dir, "double_denoised", "*" + AUDIO_ID))):
            tag = os.path.basename(path).removesuffix(AUDIO_ID)
            seg_path = os.path.join(wav_dir, tag + ".txt")
            if not os.path.isfile(seg_path) or os.path.getsize(seg_path) == 0:
                no_segments += 1
                continue
            sr, audio = _read_wav(path)
            file_len = len(audio) / sr
            on, off = np.loadtxt(seg_path, usecols=(0, 1), ndmin=2).T
            for a, b in zip(on, off):
                if min_dur <= b - a <= max_dur and b <= file_len:
                    bg_on, bg_off = background_next_to(a, b, on, off, file_len, margin)
                    rows.append({"marmoset": marmoset, "session": session, "call_type": tag.split("_")[-1],
                                 "audio_file": path, "onset": a, "offset": b, "bg_onset": bg_on, "bg_offset": bg_off})
    assert rows, f"no calls found; expected {marmo_dir}/<marmoset>/vocs/s*/wavfiles/double_denoised/*{AUDIO_ID}"
    if no_segments:
        print(f"{no_segments} audio files have no segments")
    calls = pd.DataFrame(rows)
    keys = ["marmoset", "session", "call_type"]
    calls = calls.sample(frac=1, random_state=seed).groupby(keys).head(max_calls_per_session).sort_index().reset_index(drop=True)
    calls["chunk"] = calls[keys].agg("_".join, axis=1)
    calls["background_file"] = calls.audio_file
    if background_subdir:
        calls["background_file"] = [
            os.path.join(os.path.dirname(os.path.dirname(p)), background_subdir,
                         os.path.basename(p).removesuffix(AUDIO_ID) + background_audio_id) for p in calls.audio_file]
        missing = [p for p in calls.background_file.unique() if not os.path.isfile(p)]
        assert not missing, f"{len(missing)} background files not found, e.g. {missing[0]}"
    calls.to_csv(os.path.join(save_dir, "calls.csv"), index=False)

    calls["duration"] = calls.offset - calls.onset
    calls.groupby(["call_type", "marmoset", "session"]).agg(
        n_calls=("onset", "size"), n_background=("bg_onset", "count"), median_duration=("duration", "median"),
    ).to_csv(os.path.join(save_dir, "sessions.csv"))
    print(calls.groupby(["call_type", "marmoset"]).agg(
        n_sessions=("session", "nunique"), n_calls=("onset", "size"), n_background=("bg_onset", "count"),
        median_duration=("duration", "median")).to_string())


def _load_calls(save_dir):
    return pd.read_csv(os.path.join(save_dir, "calls.csv"), dtype={k: str for k in ("marmoset", "session", "call_type")})


def embed(save_dir, model_path, min_freq=500.0, max_freq=25000.0, voiced_db=25.0, context=0.05, max_len_t=4.0,
          device="cuda"):
    """see `group_decoding.embed_calls`"""
    embed_calls(_load_calls(save_dir), save_dir, model_path, min_freq, max_freq, voiced_db, context, max_len_t, device)


def baselines(save_dir, min_freq=500.0, max_freq=25000.0, fmax_yin=20000.0, n_jobs=4):
    """see `group_decoding.baseline_features`. One file per call type; finished ones are not redone"""
    os.makedirs(os.path.join(save_dir, "baselines"), exist_ok=True)
    for call_type, calls in _load_calls(save_dir).groupby("call_type"):
        path = os.path.join(save_dir, "baselines", call_type + ".pkl")
        if not os.path.isfile(path):
            out = baseline_features(calls, min_freq, max_freq, fmax_yin, n_jobs)
            with open(path, "wb") as f:
                pickle.dump(out, f)


# ------------------------------------------------------------------ decode


def _usable(calls, long_enough, min_calls, min_calls_per_session):
    """
    which calls to use: long enough, from sessions with at least `min_calls_per_session` of them, and from marmosets with
    at least 2 such sessions and `min_calls` calls
    """
    use = pd.Series(long_enough, index=calls.index)
    use &= use.groupby([calls.marmoset, calls.session]).transform("sum") >= min_calls_per_session
    n_sessions = calls.session.where(use).groupby(calls.marmoset).transform("nunique")
    use &= (n_sessions >= 2) & (use.groupby(calls.marmoset).transform("sum") >= min_calls)
    return use.to_numpy()


def holm(p):
    """Holm-Bonferroni adjusted p values"""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)).clip(max=1)
    out = np.empty(len(p))
    out[order] = adjusted
    return out


def _plot_spectra(feats, marmosets, window, path):
    """mean and sd over calls of each marmoset's omega and gamma modulation spectra"""
    _, freqs = modulation_bands(window)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axs, ("omega", "gamma")):
        for i, m in enumerate(np.unique(marmosets)):
            x = feats[key][marmosets == m, 1:]
            ax.plot(freqs, x.mean(0), color=plt.get_cmap("tab10")(i), label=m)
            ax.fill_between(freqs, x.mean(0) - x.std(0), x.mean(0) + x.std(0), color=plt.get_cmap("tab10")(i), alpha=0.2, lw=0)
        ax.set_xscale("log")
        format_axis(ax, title=rf"$\{key}$", xlabel="Modulation frequency (Hz)", ylabel="log10 power")
    axs[0].legend(frameon=False)
    fig.savefig(path, transparent=True, bbox_inches="tight")
    plt.close(fig)


def _plot_by_call_type(table, path, shown=("ouro", "pitch", "acoustic", "duration", "background")):
    call_types = list(table.call_type.unique())
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(call_types)), 4))
    width = 0.8 / len(shown)
    for k, rep in enumerate(shown):
        t = table[table.representation == rep].set_index("call_type").reindex(call_types)
        x = np.arange(len(call_types)) + (k - (len(shown) - 1) / 2) * width
        ax.bar(x, t.accuracy, width, label=rep, yerr=[(t.accuracy - t.ci_low).clip(0), (t.ci_high - t.accuracy).clip(0)],
               error_kw={"lw": 1})
    chance = table.groupby("call_type").chance.first()[call_types]
    ax.hlines(chance, np.arange(len(call_types)) - 0.45, np.arange(len(call_types)) + 0.45, color="k", ls="--", lw=1,
              label="chance")
    ax.set_xticks(range(len(call_types)), [f"{c}\n(n = {round(1 / v)})" for c, v in chance.items()])
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    format_axis(ax, xlabel="Call type (number of marmosets)", ylabel="Marmoset accuracy, held-out sessions")
    fig.savefig(path, transparent=True, bbox_inches="tight")
    plt.close(fig)


def decode(save_dir, call_types="", representations="", windows_ms="100,50,24", min_calls=50, min_calls_per_session=5,
           n_dims=10, max_folds=5, n_repeats=2, n_perm=500, n_boot=2000, seed=0, n_jobs=4):
    """
    call_types, representations: comma separated subsets (default: all)
    windows_ms: modulation windows to choose from, for each call type (see module docstring)
    min_calls, min_calls_per_session: marmosets and sessions with fewer calls of a type are left out for that type
    n_repeats: random assignments of sessions to folds that are averaged, for the real and the permuted labels alike
    """
    def as_list(x):
        return [str(v).strip() for v in (x if isinstance(x, (list, tuple)) else str(x).split(","))]

    reps = parse_representations(representations)
    windows = [int(w) for w in as_list(windows_ms)]
    all_calls = _load_calls(save_dir)
    settings = {"n_dims": n_dims, "max_folds": max_folds, "n_repeats": n_repeats, "n_perm": n_perm, "n_boot": n_boot,
                "seed": seed}
    tables, info = [], {}
    for call_type in as_list(call_types) if call_types else sorted(all_calls.call_type.unique()):
        calls = all_calls[all_calls.call_type == call_type]
        trajs, bgs = load_frames(calls, save_dir)
        lengths = np.array([sound_length(t) for t in trajs])
        use = _usable(calls, lengths >= min(windows), min_calls, min_calls_per_session)
        if calls.marmoset[use].nunique() >= 2:
            window = choose_window(lengths[use], calls.marmoset.to_numpy()[use], windows)
            use = _usable(calls, lengths >= window, min_calls, min_calls_per_session)
        if calls.marmoset[use].nunique() < 2:
            print(f"\n=== {call_type}: skipped, fewer than 2 marmosets with 2 sessions and enough calls")
            continue
        left_out = sorted(set(calls.marmoset) - set(calls.marmoset[use]))
        print(f"\n=== {call_type}: {use.sum()} of {len(calls)} calls, {window} ms windows, left out: {left_out or 'nobody'}")
        base = None
        if {"acoustic", "spec", "umap"} & set(reps):
            with open(os.path.join(save_dir, "baselines", call_type + ".pkl"), "rb") as f:
                base = {k: v[use] for k, v in pickle.load(f).items()}
        keep = np.flatnonzero(use)
        calls, trajs, bgs = calls.iloc[keep], [trajs[i] for i in keep], [bgs[i] for i in keep]
        marmosets = calls.marmoset.to_numpy()
        out_dir = os.path.join(save_dir, "decode", call_type)
        os.makedirs(out_dir, exist_ok=True)

        feats, has_bg, r2 = call_features(calls, trajs, bgs, reps, n_dims, base, window, windows, marmosets, seed)
        table, *details = evaluate(feats, has_bg, marmosets, calls.session.to_numpy(), reps, "session", n_jobs=n_jobs,
                                   **settings)
        save_results(out_dir, table, *details, sorted(set(marmosets)), "session", "marmoset")
        _plot_spectra(feats, marmosets, window, os.path.join(out_dir, "modulation_spectra.svg"))
        info[call_type] = {
            "window_ms": window, "n_calls": len(calls), "marmosets_left_out": left_out,
            "sessions_per_marmoset": calls.groupby("marmoset").session.nunique().to_dict(),
            "omega_vs_pitch": pitch_agreement(trajs, r2, os.path.join(out_dir, "omega_vs_pitch.svg"))}
        tables.append(table.assign(call_type=call_type, window_ms=window))
    assert tables, "no call type has enough data; see sessions.csv, --min-calls and --min-calls-per-session"

    table = pd.concat(tables, ignore_index=True)
    table["p_holm"] = table.groupby("representation").p.transform(holm)
    first = ["call_type", "representation", "accuracy", "ci_low", "ci_high", "chance", "p", "p_holm"]
    table = table[first + [c for c in table if c not in first]]
    table.to_csv(os.path.join(save_dir, "decode", "by_call_type.csv"), index=False)
    with open(os.path.join(save_dir, "decode", "summary.json"), "w") as f:
        json.dump({"settings": {**settings, "min_calls": min_calls, "min_calls_per_session": min_calls_per_session},
                   "call_types": info}, f, indent=2)
    _plot_by_call_type(table, os.path.join(save_dir, "decode", "by_call_type.svg"))
    print("\n" + table[table.representation.isin(["ouro", "background"])][first].round(3).to_string(index=False))


def run(marmo_dir, save_dir, model_path, background_subdir="", background_audio_id=".wav", device="cuda", n_jobs=4, n_perm=500):
    """every step with default settings; steps already done in `save_dir` are not repeated, except the decoding"""
    if not os.path.isfile(os.path.join(save_dir, "calls.csv")):
        sessions(marmo_dir, save_dir, background_subdir=background_subdir, background_audio_id=background_audio_id)
    embed(save_dir, model_path, device=device)
    baselines(save_dir, n_jobs=n_jobs)
    decode(save_dir, n_jobs=n_jobs, n_perm=n_perm)


if __name__ == "__main__":
    fire.Fire({"run": run, "sessions": sessions, "embed": embed, "baselines": baselines, "decode": decode})

"""
Gerbils: do omega and gamma identify the family that made a call, on days the decoder has never seen, and is that
more than pitch, call length or the recording setup? (Plan items G1-G4 and G6.)

    sessions   match recordings to families and days, choose calls and, next to each call, a piece of background
               as long as the call (or as fits)                     -> SAVE/calls.csv, SAVE/sessions.csv (check these first: no GPU needed)
    embed      omega, gamma, the nonlinearity's weights and an independent pitch estimate, on 1 ms frames, for every
               call and background piece      -> SAVE/frames/<session>.pkl
    baselines  acoustic features and spectrogram images of the same calls    -> SAVE/baselines.pkl
    decode     family decoding from every representation, with statistics    -> SAVE/decode_<group-by>/
    run        all of the above

    properties what omega, gamma and the weights measure, without using families (G4): how much of each is explained by
               pitch, amplitude and spectral shape. Needs only `sessions` and `embed`   -> SAVE/properties/
               (see latent_properties.py)

    python -m analysis_scripts.gerbil_decoding run --audio-dir SANES/double_denoised --seg-dir SANES \
        --metadata SANES/vocalization_df.csv --model-path MODELS/gerbil_12_19_25 --save-dir SAVE

Calls of different lengths
--------------------------
Nothing is warped, cropped or padded to a common length. Each call is reduced to a fixed number of features that are
averages over time: the mean of a trajectory, and its log modulation spectrum averaged over 24 ms windows (so at the same
resolution for every call, unlike an FFT of the whole call, whose resolution and size depend on its length). A longer
call gives a less noisy estimate of the same quantities, not different ones. Calls with less than 24 ms of sound are left
out. Length itself is decoded separately (`duration`), to show how much families differ in it.

Representations (all reduced to --n-dims principal components, if they have more)
---------------
    ouro, omega, gamma, weights     omega and gamma together; each alone; the polynomial weights of the nonlinearity
    pitch                           the pitch contour, summarized exactly like omega (G3)
    acoustic                        mean and sd of the SAT features (G3)
    spec, umap                      PCA / UMAP of the call's spectrogram image (G3). Images are padded, so these do
                                    contain call length
    ouro_resid, gamma_resid,        after regressing out pitch: first frame by frame (cubic in log pitch, plus its
    weights_resid                   slope), then call by call (all pitch features and their squares) (G4)
    background                      omega and gamma of the background next to the calls. Should be at chance (G2)
    duration, loudness              call length; call RMS and peak. Loudness above chance could be microphone gain

Statistics (G6)
---------------
    - whole days (or --group-by session) are held out. Every fold tests on at least one unseen day of every family
    - recordings count equally within a family, and families count equally, in training and in the accuracy, so
      chance is 1 / number of families
    - p values permute family labels across days, not calls. With few days few permutations exist; the smallest p that
      could have been obtained is reported next to p
    - 95% intervals resample days within each family. They do not include the variability of families
    - PCA, UMAP and the pitch regressions never see family labels and are fit once, on all calls; the scaler and the
      classifier are fit on training days only

Notes
-----
    - the `*_funcs.pkl` files made by gerbilnalysis.py are not used: its `funcs_by_step` ran gamma and the weights
      through the omega encoder, so those gammas are wrong. Everything is recomputed with `model.get_funcs`
    - pitch is the strongest smooth ridge of the spectrogram between --min-freq and --max-freq. For calls whose
      strongest harmonic is not the fundamental it follows that harmonic
    - the pitch feature within `acoustic` is SAT's (YIN), which reports subharmonics for calls above about 25 kHz; `pitch`
      is the ridge above and does not have that problem
    - days are read from the file names (YYYY_MM_DD_...)
"""

import glob
import json
import os
import pickle
import re

import fire
import numpy as np
import pandas as pd

from analysis_scripts.group_decoding import (
    MOD_WIN, background_next_to, baseline_features, call_features, embed_calls, evaluate, load_frames,
    parse_representations, pitch_agreement, save_results, sound_length,
)
from analysis_scripts.latent_properties import explain_latents
from data.load_data import _read_wav


# ------------------------------------------------------------------ sessions


def _tag(filename, audio_id=".wav"):
    """recording name, without folder, extension or the denoising suffix"""
    name = os.path.basename(str(filename))
    for suffix in (audio_id, ".wav", "_cleaned"):
        name = name.removesuffix(suffix)
    return name


def sessions(audio_dir, seg_dir, metadata, save_dir, audio_id="_cleaned.wav", seg_id=".txt", family_col="cohort",
             file_col="audio_filename", min_dur=0.03, max_dur=5.0, max_calls_per_session=300, margin=0.02, seed=0):
    """
    metadata: csv with one row per vocalization, giving its recording (`file_col`) and family (`family_col`).
        Call times come from the segment files, <recording><seg_id>, not from here
    max_calls_per_session: a random sample of this many calls is used from longer recordings
    margin: background stays this far (s) from any call
    """
    os.makedirs(save_dir, exist_ok=True)
    meta = pd.read_csv(metadata, usecols=[file_col, family_col]).dropna()
    families = meta.groupby(meta[file_col].map(lambda f: _tag(f, audio_id)))[family_col].unique()
    rng = np.random.default_rng(seed)
    rows, skipped = [], []
    audio_files = sorted(glob.glob(os.path.join(audio_dir, "*" + audio_id)))
    assert audio_files, f"no *{audio_id} files in {audio_dir}"
    for path in audio_files:
        tag = _tag(path, audio_id)
        seg_path = os.path.join(seg_dir, tag + seg_id)
        day = re.match(r"\d{4}_\d{2}_\d{2}", tag)
        if tag not in families or len(families[tag]) != 1 or day is None or not os.path.isfile(seg_path):
            skipped.append(tag)
            continue
        sr, audio = _read_wav(path)
        segs = np.loadtxt(seg_path, usecols=(0, 1), ndmin=2)
        if len(segs) == 0:
            skipped.append(tag)
            continue
        on, off = segs.T
        ok = np.flatnonzero((off - on >= min_dur) & (off - on <= max_dur) & (off <= len(audio) / sr))
        if len(ok) > max_calls_per_session:
            ok = np.sort(rng.choice(ok, max_calls_per_session, replace=False))
        for i in ok:
            bg_on, bg_off = background_next_to(on[i], off[i], on, off, len(audio) / sr, margin)
            rows.append({"family": str(families[tag][0]), "day": day.group(), "session": tag, "onset": on[i],
                         "offset": off[i], "bg_onset": bg_on, "bg_offset": bg_off})
    if skipped:
        print(f"WARNING: skipped {len(skipped)} recordings without exactly one family, a date in the name, or "
              f"segments: {skipped[:5]}{'...' if len(skipped) > 5 else ''}")
    assert rows, "no usable calls; check --metadata, --audio-id and --seg-id"
    calls = pd.DataFrame(rows)
    calls["duration"] = calls.offset - calls.onset
    calls.to_csv(os.path.join(save_dir, "calls.csv"), index=False)
    by_session = calls.groupby(["family", "day", "session"]).agg(
        n_calls=("onset", "size"), n_background=("bg_onset", "count"), median_duration=("duration", "median"))
    by_session.to_csv(os.path.join(save_dir, "sessions.csv"))
    print(by_session.reset_index().to_string(index=False))
    print(calls.groupby("family").agg(n_days=("day", "nunique"), n_sessions=("session", "nunique"),
                                      n_calls=("onset", "size"), median_duration=("duration", "median")))
    shared = calls.groupby("day").family.nunique()
    print(f"days with more than one family: {int((shared > 1).sum())} of {len(shared)}")


def embed(audio_dir, save_dir, model_path, audio_id="_cleaned.wav", background_audio_dir="", background_audio_id=".wav",
          min_freq=500.0, max_freq=60000.0, voiced_db=25.0, context=0.05, max_len_t=1.0, device="cuda"):
    """
    see `group_decoding.embed_calls`
    background_audio_dir: take the background from these recordings (e.g. before denoising) instead of the ones the
        calls are from. Denoising can remove the very background noise the control is about
    """
    calls = _with_files(save_dir, audio_dir, audio_id)
    if background_audio_dir:
        calls["background_file"] = [os.path.join(background_audio_dir, t + background_audio_id) for t in calls.session]
    embed_calls(calls, save_dir, model_path, min_freq, max_freq, voiced_db, context, max_len_t, device)


def baselines(audio_dir, save_dir, audio_id="_cleaned.wav", min_freq=500.0, max_freq=60000.0, fmax_yin=30000.0, n_jobs=4):
    """see `group_decoding.baseline_features`"""
    out = baseline_features(_with_files(save_dir, audio_dir, audio_id), min_freq, max_freq, fmax_yin, n_jobs)
    with open(os.path.join(save_dir, "baselines.pkl"), "wb") as f:
        pickle.dump(out, f)


def _with_files(save_dir, audio_dir, audio_id):
    """calls.csv, with the audio file of each call; trajectories are saved in one file per recording"""
    calls = pd.read_csv(os.path.join(save_dir, "calls.csv"))
    calls["chunk"] = calls.session
    calls["audio_file"] = [os.path.join(audio_dir, t + audio_id) for t in calls.session]
    calls["background_file"] = calls.audio_file
    return calls


# ------------------------------------------------------------------ decode


def decode(save_dir, group_by="day", representations="", n_dims=10, max_folds=5, n_repeats=5, n_perm=500, n_boot=2000,
           seed=0, n_jobs=4):
    """
    group_by: "day" or "session": what is held out, permuted and resampled. Recordings from one day share more than
        the family does, so use sessions only if families have too few days
    representations: comma separated subset (default: all)
    n_repeats: random assignments of days to folds that are averaged, for the real and the permuted labels alike
    """
    assert group_by in ("day", "session")
    reps = parse_representations(representations)
    out_dir = os.path.join(save_dir, f"decode_{group_by}")
    os.makedirs(out_dir, exist_ok=True)
    calls = pd.read_csv(os.path.join(save_dir, "calls.csv"), dtype={"family": str})
    calls["chunk"] = calls.session
    trajs, bgs = load_frames(calls, save_dir)

    long_enough = np.array([sound_length(t) >= MOD_WIN for t in trajs])
    print(f"{(~long_enough).sum()} of {len(calls)} calls have less than {MOD_WIN} ms of sound and are left out")
    n_groups = calls[long_enough].groupby("family")[group_by].nunique()
    too_few = n_groups.index[n_groups < 2].tolist()
    if too_few:
        print(f"WARNING: leaving out families with fewer than 2 {group_by}s: {too_few}"
              + ("; --group-by session may keep them" if group_by == "day" else ""))
    keep = np.flatnonzero(long_enough & ~calls.family.isin(too_few).to_numpy())
    calls = calls.iloc[keep]
    trajs, bgs = [trajs[i] for i in keep], [bgs[i] for i in keep]
    families = sorted(calls.family.unique())
    assert len(families) >= 2, f"need at least 2 families with 2 or more {group_by}s"

    base = None
    if {"acoustic", "spec", "umap"} & set(reps):
        with open(os.path.join(save_dir, "baselines.pkl"), "rb") as f:
            base = {k: v[keep] for k, v in pickle.load(f).items()}
    feats, has_bg, r2 = call_features(calls, trajs, bgs, reps, n_dims, base, seed=seed)
    pitch_stats = pitch_agreement(trajs, r2, os.path.join(out_dir, "omega_vs_pitch.svg"))
    print("omega vs pitch:", json.dumps(pitch_stats, indent=2))

    settings = {"n_dims": n_dims, "max_folds": max_folds, "n_repeats": n_repeats, "n_perm": n_perm, "n_boot": n_boot,
                "seed": seed}
    df, *details = evaluate(feats, has_bg, calls.family.to_numpy(), calls[group_by].to_numpy(), reps, group_by,
                            n_jobs=n_jobs, **settings)
    save_results(out_dir, df, *details, families, group_by, "family")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"group_by": group_by, "families": families, "families_left_out": too_few,
                   "groups_per_family": n_groups.to_dict(), "n_calls": len(calls),
                   "calls_too_short": int((~long_enough).sum()), "omega_vs_pitch": pitch_stats, "settings": settings,
                   "decoding": json.loads(df.to_json(orient="records"))}, f, indent=2)


def properties(save_dir, n_shifts=200, seed=0):
    """see `latent_properties.explain_latents`; recordings are what is held out"""
    calls = pd.read_csv(os.path.join(save_dir, "calls.csv"))
    calls["chunk"] = calls.session
    trajs, _ = load_frames(calls, save_dir)
    explain_latents(trajs, calls.session.to_numpy(), os.path.join(save_dir, "properties"), n_shifts, seed)


def run(audio_dir, seg_dir, metadata, model_path, save_dir, audio_id="_cleaned.wav", background_audio_dir="",
        group_by="day", device="cuda", n_jobs=4, n_perm=500):
    """every step with default settings; steps already done in `save_dir` are not repeated, except the decoding"""
    if not os.path.isfile(os.path.join(save_dir, "calls.csv")):
        sessions(audio_dir, seg_dir, metadata, save_dir, audio_id=audio_id)
    embed(audio_dir, save_dir, model_path, audio_id=audio_id, background_audio_dir=background_audio_dir, device=device)
    if not os.path.isfile(os.path.join(save_dir, "baselines.pkl")):
        baselines(audio_dir, save_dir, audio_id=audio_id, n_jobs=n_jobs)
    decode(save_dir, group_by=group_by, n_jobs=n_jobs, n_perm=n_perm)


if __name__ == "__main__":
    fire.Fire({"run": run, "sessions": sessions, "embed": embed, "baselines": baselines, "decode": decode,
               "properties": properties})

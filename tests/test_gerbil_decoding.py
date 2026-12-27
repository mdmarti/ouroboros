"""decoding from calls of different lengths (analysis_scripts/group_decoding.py), and its use for gerbil families"""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.io import wavfile

from analysis_scripts import gerbil_decoding, group_decoding as gd
from train.train import save_model


def _ar1(n, rng, phi=0.8):
    x = np.zeros(n + 50)
    for i in range(1, len(x)):
        x[i] = phi * x[i - 1] + rng.standard_normal()
    return x[50:]


@pytest.mark.parametrize("window, lengths", [(24, (25, 400)), (100, (105, 900))])
def test_features_do_not_depend_on_length(window, lengths):
    rng = np.random.default_rng(0)
    short, long = (np.stack([gd.trajectory_features(_ar1(n, rng), window=window) for _ in range(1500)]) for n in lengths)
    assert short.shape == long.shape == (1500, {24: 13, 100: 12}[window])
    np.testing.assert_allclose(short.mean(0), long.mean(0), atol=0.06)


def test_silent_frames_are_ignored():
    x = np.sin(np.arange(100) / 5.0)
    voiced = np.ones(100, dtype=bool)
    voiced[:10] = voiced[40:44] = False
    corrupted = np.where(voiced, x, 1e6)
    np.testing.assert_allclose(gd.trajectory_features(corrupted, voiced), gd.trajectory_features(x, voiced))


def test_pitch_ridge_follows_an_ultrasonic_sweep():
    sr = 125000
    t = np.arange(int(0.1 * sr)) / sr
    f = 20000 + 100000 * t
    x = np.sin(2 * np.pi * np.cumsum(f) / sr) + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    centers = np.arange(500, len(t) - 500, 125)
    pitch, *_ = gd.pitch_ridge(x, centers, sr, 500, 60000)
    np.testing.assert_allclose(pitch, f[centers], rtol=0.01)


def test_frame_average_is_centered():
    x = torch.arange(1000, dtype=torch.float32)[:, None].repeat(1, 2)
    centers = np.arange(100, 900, 20)
    np.testing.assert_allclose(gd.frame_average(x, centers, 20000)[:, 0], centers, atol=0.51)


def test_background_avoids_all_calls():
    on, off = np.array([1.0, 1.5, 4.0, 4.6]), np.array([1.2, 1.9, 4.5, 4.9])
    pieces = [gd.background_next_to(on[i], off[i], on, off, 5.0, 0.02, 0.05) for i in range(4)]
    for i, (a, b) in enumerate(pieces[:3]):
        assert np.isclose(b - a, off[i] - on[i])
        assert all(b <= s or a >= e for s, e in zip(on, off)) and 0 <= a and b <= 5
    np.testing.assert_allclose(pieces[3], (4.52, 4.58))  # no room for 0.3 s, but for 0.06 s
    assert np.isnan(gd.background_next_to(0.05, 0.95, np.array([0.05]), np.array([0.95]), 1.0, 0.02, 0.05)).all()


def test_pitch_is_removed():
    rng = np.random.default_rng(0)
    trajs = []
    for _ in range(40):
        T = rng.integers(30, 200)
        pitch = np.exp(np.cumsum(rng.normal(0, 0.02, T)) + 9)
        gamma = 2 * np.log(pitch) + rng.normal(0, 0.01, T)
        own = rng.standard_normal((T, 1))
        trajs.append({"pitch": pitch, "omega": pitch, "gamma": gamma, "weights": own, "voiced": np.ones(T, bool)})
    resid, r2 = gd.remove_pitch(trajs)
    assert r2[0] > 0.999 and r2[1] > 0.95 and r2[2] < 0.05
    assert [len(r) for r in resid] == [len(t["pitch"]) for t in trajs]
    pooled = np.concatenate(resid)
    assert abs(np.corrcoef(pooled[:, 1], np.concatenate([np.log(t["pitch"]) for t in trajs]))[0, 1]) < 0.01


def test_folds_hold_out_whole_days_of_every_family():
    family = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    fold = gd._group_folds(family, 2, np.random.default_rng(0))
    for k in range(2):
        assert set(family[fold == k]) == set(family[fold != k]) == {0, 1, 2}


def _days(n_days, n_calls, day_effect, family_effect, rng, n_fam=2, dims=4):
    family = np.repeat(np.arange(n_fam), n_days)
    group = np.repeat(np.arange(len(family)), n_calls)
    X = rng.standard_normal((len(group), dims))
    X += day_effect * rng.standard_normal((len(family), dims))[group]
    X[:, 0] += family_effect * family[group]
    return X, group, family


def test_day_effects_alone_are_not_significant_but_family_effects_are():
    ps = {}
    for name, fam_eff in (("day", 0.0), ("family", 6.0)):
        ps[name] = []
        for s in range(4):
            X, group, family = _days(4, 30, 1.0, fam_eff, np.random.default_rng(s))
            acc = gd.accuracy(gd.decode_groups(X, group, family, 4, 1, 0)[0], family)
            p, p_min, null = gd.permutation_test(X, group, family, acc, 4, 1, 100, 0, 1)
            assert len(null) == 70 and p_min == pytest.approx(2 / 70)  # exact: 8 choose 4 labelings
            ps[name].append(p)
    assert np.median(ps["day"]) > 0.1
    assert np.median(ps["family"]) <= 0.05


def test_length_alone_is_only_decodable_from_duration():
    """two families whose calls differ in length and in nothing else"""
    rng = np.random.default_rng(1)
    family = np.repeat([0, 1], 4)
    group = np.repeat(np.arange(8), 60)
    lengths = np.where(family[group] == 0, rng.integers(30, 60, len(group)), rng.integers(200, 300, len(group)))
    X = np.stack([gd.trajectory_features(_ar1(n, rng)) for n in lengths])
    acc = {}
    for name, feat in (("traj", X), ("duration", np.log(lengths)[:, None])):
        acc[name] = gd.accuracy(gd.decode_groups(gd._reduce(feat, 10), group, family, 4, 2, 0)[0], family)
    assert acc["duration"] > 0.99
    assert 0.4 < acc["traj"] < 0.6, acc


@pytest.fixture
def gerbil_like(tmp_path, make_model):
    """2 families x 3 days, one recording each, calls of 40-200 ms; family 1 sings an octave higher"""
    sr = 40000
    audio_dir, seg_dir = tmp_path / "audio", tmp_path / "segs"
    audio_dir.mkdir(), seg_dir.mkdir()
    rng = np.random.default_rng(0)
    meta = []
    for i in range(6):
        fam = i % 2
        tag = f"2020_07_{10 + i:02d}_12_00_00_000000_merged"
        y, onoffs, t0 = 0.003 * rng.standard_normal(4 * sr), [], 0.3
        for _ in range(6):
            dur = rng.uniform(0.04, 0.2)
            t = np.arange(int(dur * sr)) / sr
            f = 3000 * (1 + fam) * (1 + 0.1 * np.sin(2 * np.pi * 30 * t))
            y[int(t0 * sr) : int(t0 * sr) + len(t)] += 0.3 * np.sin(2 * np.pi * np.cumsum(f) / sr)
            onoffs.append((t0, t0 + dur))
            t0 += dur + 0.35
            meta.append({"audio_filename": tag + ".wav", "cohort": f"c{fam}"})
        wavfile.write(audio_dir / f"{tag}_cleaned.wav", sr, (y * 32767).astype(np.int16))
        np.savetxt(seg_dir / f"{tag}.txt", onoffs)
    pd.DataFrame(meta).to_csv(tmp_path / "meta.csv", index=False)
    model = make_model(tau=1 / sr)
    (tmp_path / "model").mkdir()
    save_model(model, torch.optim.Adam(model.parameters()), str(tmp_path / "model" / "checkpoint_1.tar"),
               n_layers=2, d_state=4, d_conv=4, expand_factor=2)
    return tmp_path


def test_end_to_end(gerbil_like):
    d = gerbil_like
    gerbil_decoding.run(str(d / "audio"), str(d / "segs"), str(d / "meta.csv"), str(d / "model"), str(d / "out"), device="cpu",
           n_jobs=1, n_perm=20)
    out = d / "out" / "decode_day"
    df = pd.read_csv(out / "decoding.csv").set_index("representation")
    assert set(df.index) == set(gd.REPRESENTATIONS)
    assert df.loc["pitch", "accuracy"] > 0.95  # an octave apart
    assert df.n_dims.max() <= 10 and (df.n_calls == 36).all()
    assert df.loc[["acoustic", "ouro", "background"], "n_dims"].min() >= 6  # i.e. real features, not constants
    s = json.load(open(out / "summary.json"))
    assert s["families"] == ["c0", "c1"] and s["groups_per_family"] == {"c0": 3, "c1": 3}
    for name in ("decoding.svg", "confusions.svg", "omega_vs_pitch.svg", "accuracy_per_day.csv"):
        assert (out / name).is_file()

"""learning over weeks in one bird (analysis_scripts/juvenile_learning.py)"""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.io import wavfile

from analysis_scripts import juvenile_learning as jl
from analysis_scripts.common import embed_vocalizations
from train.train import save_model

AGES, U = np.arange(65, 98), np.linspace(0, 1, 33)
SHAPE = 0.6 * np.sin(np.linspace(0, 6, 200))
CURVES = {"linear": U, "levels": np.minimum(1, 2.6 * U), "half": np.where(U < 0.5, 2 * U, 1.5 - U), "returns": 1 - np.abs(2 * U - 1)}


def _noise(rng, rho=0.3):
    """alike on neighbouring days and at neighbouring times"""
    kernel = np.hanning(17) / np.linalg.norm(np.hanning(17))
    e = np.stack([np.convolve(rng.standard_normal(232), kernel, "same")[16:-16] for _ in AGES])
    for d in range(1, len(AGES)):
        e[d] = rho * e[d - 1] + np.sqrt(1 - rho**2) * e[d]
    return 0.15 * e


def _days(rng, curve, n_sim=300):
    return jl._Days(AGES, curve[:, None] * SHAPE + _noise(rng), 5, n_sim, rng)


def test_spline_contains_the_line():
    basis = jl._spline_basis(AGES, 5)
    assert basis.shape == (33, 5) and np.linalg.matrix_rank(basis) == 5
    np.testing.assert_allclose(jl._hat(basis) @ AGES, AGES)


def test_noise_model():
    rng = np.random.default_rng(0)
    days = [_days(rng, CURVES["levels"], 50) for _ in range(20)]
    assert np.mean([d.rho for d in days]) == pytest.approx(0.3, abs=0.12)
    assert np.mean([d.sd.mean() for d in days]) == pytest.approx(0.15, rel=0.12)
    assert np.mean([d.noise.std() for d in days]) == pytest.approx(0.15, rel=0.12)


@pytest.mark.parametrize("curve, value", [("linear", 1), ("levels", 0), ("half", -0.5), ("returns", -1)])
def test_continuation(curve, value):
    rng = np.random.default_rng(1)
    r = [jl.continuation(_days(rng, CURVES[curve]), 5)[0] for _ in range(8)]
    assert np.mean([x["continuation"] for x in r]) == pytest.approx(value, abs=0.2)
    if value < 0:
        assert all(x["p_return"] < 0.05 for x in r)
        if value == -1:  # half as large a return is found for the whole trajectory, but rarely at single times
            assert np.mean([x["share_returns"] for x in r]) > 0.1
    elif value > 0:
        assert all(x["p_return"] > 0.05 and x["share_returns"] == 0 for x in r)


def test_linearity():
    rng = np.random.default_rng(2)
    linear, curved = ([jl.linearity(_days(rng, CURVES[c])) for _ in range(20)] for c in ("linear", "returns"))
    assert np.mean([r["p_not_linear"] < 0.05 for r, _ in linear]) <= 0.2 and all(r["p_not_linear"] < 0.05 for r, _ in curved)
    assert np.mean([r["linear_share"] for r, _ in linear]) > 0.9 and np.mean([r["linear_share"] for r, _ in curved]) < 0.2
    slope = np.mean([t["slope_per_day"] for _, t in linear], axis=0)
    np.testing.assert_allclose(slope, SHAPE / 32, atol=0.004)


def test_moving_average():
    rng = np.random.default_rng(0)
    Z, start = [rng.standard_normal((n, 3)) for n in (5, 9)], np.ones(3)
    state, expected = start, []
    for z in np.concatenate(Z):
        state = 0.1 * z + 0.9 * state
        expected.append(state)
    average = jl._moving_average(Z, start, 0.1)
    assert [len(a) for a in average] == [5, 9]
    np.testing.assert_allclose(np.concatenate(average), expected)


def test_order_of_onsets():
    """the first half of the syllable starts to change on day 72, the second half on day 84"""
    late = np.tile(np.arange(100) >= 50, 2)

    def days(length, df):
        rng = np.random.default_rng(3)
        m = np.where(late, np.clip(AGES - 84, 0, length)[:, None], np.clip(AGES - 72, 0, length)[:, None]) * 1.5 / length
        return jl._Days(AGES, m + _noise(rng), df, 300, rng)

    d = days(10, 5)
    _, t, _ = jl.onset(d, [np.repeat(x[None], 100, 0) for x in d.m], 0.01, 5, 3)
    first, second = np.nanmedian(t["onset_age"][~late]), np.nanmedian(t["onset_age"][late])
    assert 72 < first < 81 and 84 < second < 93
    assert days(5, 5).rho > 0.7 > 0.6 > days(5, 9).rho  # too abrupt for the curve: `analyze` warns, and says to raise df


def _pickle(path, rng, curve, gain):
    """within a day the song moves by `gain` of the daily step, and at night by 1 - gain"""
    omega, gamma = [], []
    for c, noise in zip(curve, 0.3 * _noise(rng)):
        n, step = 120, curve[1] - curve[0]
        level = c + gain * step * np.linspace(-0.5, 0.5, n)
        x = level[:, None] * SHAPE * 5 + noise + 0.5 * rng.standard_normal((n, 200))
        omega.append(np.repeat(0.8 + 0.01 * x[:, :100], 2, axis=1))
        gamma.append(np.repeat(0.1 * x[:, 100:], 2, axis=1))
    days = [int((pd.Timestamp("2021-12-21") + pd.Timedelta(days=int(a))).strftime("%Y%m%d")) for a in AGES]
    with open(path, "wb") as f:
        pickle.dump({"omega": omega, "gamma": gamma, "days": days}, f)


def test_end_to_end(tmp_path, capsys):
    rng = np.random.default_rng(4)
    _pickle(tmp_path / jl.FILE.format("A"), rng, CURVES["linear"], 2.5)
    _pickle(tmp_path / jl.FILE.format("B"), rng, CURVES["returns"], 0)
    jl.analyze(str(tmp_path), str(tmp_path / "out"), syllables="A,B", n_sim=200, alpha=0.01)
    assert "there was a maximum" in capsys.readouterr().out
    t = pd.read_csv(tmp_path / "out" / "syllables.csv").set_index("syllable")
    assert (t.n_days == 33).all() and (t.n_renditions == 33 * 120).all()
    assert t.continuation["A"] > 0.6 and t.p_return["A"] > 0.05 and t.continuation["B"] < -0.7 and t.p_return_holm["B"] < 0.05
    assert t.p_within["A"] < 0.01 and t.within_progress["A"] > 0 > t.overnight_progress["A"] and t.p_within["B"] > 0.01
    n = pd.read_csv(tmp_path / "out" / "day_and_night.csv")
    assert n.age.min() == 65 and n.age.max() == 97
    assert {f.name for f in (tmp_path / "out").glob("*.svg")} == {"learning.svg", "continuation.svg", "day_and_night.svg"}


def test_start_time():
    assert jl._start_time("/x_1_2_3_4_5/recording_20220310_163043nrd.wav") == pytest.approx(16 + 30 / 60 + 43 / 3600)
    assert jl._start_time("recording_20220310_090507.wav") == pytest.approx(9 + 5 / 60 + 7 / 3600)
    assert jl._start_time("org545_1_3_10_9_5_7.wav") == pytest.approx(9 + 5 / 60 + 7 / 3600)
    for name in ("recording_20220310.wav", "recording_20220310_993043.wav"):
        with pytest.raises(AssertionError, match="time"):
            jl._start_time(name)


@pytest.mark.parametrize("name", ["recording_20220310_{:02d}0507nrd", "org545_1_3_10_{}_5_7"])
def test_verify(tmp_path, make_model, name, capsys):
    sr, rng, model = 20000, np.random.default_rng(0), make_model(tau=1 / 20000, n_layers=1)
    (tmp_path / "model").mkdir()
    save_model(model, torch.optim.Adam(model.parameters()), str(tmp_path / "model" / "checkpoint_1.tar"),
               n_layers=1, d_state=4, d_conv=4, expand_factor=2)
    wavs, segments = tmp_path / "bird/data/20220310/denoised", tmp_path / "bird/labeled_syllables/20220310/denoised_segments_syllablesA"
    wavs.mkdir(parents=True), segments.mkdir(parents=True)
    audio = []
    for hour in (9, 10, 15, 20):  # as text, 9 comes last
        y = 0.02 * rng.standard_normal(sr)
        onoffs = [(0.25, 0.35), (0.5, 0.62)]
        for on, off in onoffs:
            a, b = int(on * sr), int(off * sr)
            y[a:b] += 0.3 * np.sin(2 * np.pi * rng.uniform(1000, 4000) * np.arange(b - a) / sr)
        y = (y * 32767).astype(np.int16)
        wavfile.write(wavs / (name.format(hour) + ".wav"), sr, y)
        np.savetxt(segments / (name.format(hour) + ".txt"), onoffs)
        audio += [(y[int(on * sr) - 4000 : int(off * sr) + 4000] / 32768)[None, :, None] for on, off in onoffs]
    out = embed_vocalizations(model, audio, sr, smooth_len_s=0.005)
    omega, gamma = (np.stack([np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(x) - 8000), x[4000:-4000]) for x in v]) for v in out)

    def check(order, omega=omega, gamma=gamma):
        with open(tmp_path / jl.FILE.format("A"), "wb") as f:
            pickle.dump({"omega": [omega[order]], "gamma": [gamma[order]], "days": [20220310]}, f)
        jl.verify(str(tmp_path), str(tmp_path / "out"), str(tmp_path / "bird"), str(tmp_path / "model"), device="cpu")
        r = json.load(open(tmp_path / "out/verify_A_20220310.json"))
        return r["best"], r[r["best"]]

    best, r = check(np.arange(8))
    assert best == "onset to offset" and r["share_of_saved_found"] == 1 and r["order_vs_time"] == pytest.approx(1)
    assert r["hours_saved"] == r["hours_in_recordings"]
    _, r = check(np.array([4, 0, 3, 1]))
    assert r["share_of_saved_found"] == 1 and r["order_vs_time"] < 0.9 and r["hours_saved"][1] < 16 < r["hours_in_recordings"][1]

    # `embed` gives the same trajectories, in order of time
    jl.embed(str(tmp_path / "new"), str(tmp_path / "bird"), str(tmp_path / "model"), syllables="A", device="cpu")
    d = pickle.load(open(tmp_path / "new" / jl.FILE.format("A"), "rb"))
    assert d["days"] == [20220310] and np.allclose(d["omega"][0], omega, atol=1e-4) and np.allclose(d["gamma"][0], gamma, atol=1e-4)
    assert np.all(np.diff(d["hours"][0]) > 0) and np.allclose(d["duration"][0], [0.1, 0.12] * 4)
    ages, X = jl._read(tmp_path / "new" / jl.FILE.format("A"), 20211221)
    assert ages.tolist() == [79] and X[0].shape == (8, 2, 100)

    # made by the old loader: the first rendition of each recording is as long as the second
    long, _ = jl._latents(jl.load_best_model(str(tmp_path / "model"), device="cpu")[0], str(tmp_path / "bird"), 20220310, "A", 0.2, 0.005, True)
    assert not np.allclose(long[0, 0], omega[0], atol=1e-3) and np.allclose(long[1, 0], omega[1], atol=1e-4)
    best, r = check(np.arange(8), long[:, 0], long[:, 1])
    assert best.startswith("as long as") and r["share_of_saved_found"] == 1
    check(np.arange(8), long[:, 0] + 5, long[:, 1])
    assert "cannot be judged" in capsys.readouterr().out


def _song(rng, kind, n=120):
    """days of renditions x 200, in SD: a pattern within the day, and steps between days"""
    kernel = np.hanning(31) / np.linalg.norm(np.hanning(31))
    shape = lambda: np.convolve(rng.standard_normal(260), kernel, "same")[30:-30]
    same, trend, state, Z = shape(), shape(), np.zeros(200), []
    for d in AGES:
        state = state + (0.25 * trend if kind == "trend" else 0.4 * shape())
        pattern = 0.5 * (same if kind == "rhythm" else shape())
        Z.append(state + np.linspace(0, 1, n)[:, None] * pattern + rng.standard_normal((n, 200)) * 0.7 + rng.standard_normal((n, 1)) * 0.7)
    return Z


@pytest.mark.parametrize("kind", ["nothing", "rhythm", "trend"])
def test_predict(kind):
    rng, hits, values = np.random.default_rng(6), [], []
    for _ in range(12):
        t = jl.predict(AGES, _song(rng, kind), 50, rng, n_perm=200).set_index(["what", "days"])
        hits.append(t.p.dropna() < 0.05), values.append(t.value)
    hits, v = pd.concat(hits, axis=1).mean(1), pd.concat(values, axis=1).mean(1)
    assert t.n["daily pattern: similarity", 1] == 32 and t.n["daily pattern: skill", 5] == 28
    if kind == "nothing":
        assert abs(v["daily pattern: similarity", 1]) < 0.15 and abs(v["direction: similarity", 1]) < 0.1 and hits.mean() < 0.15
        assert v["daily pattern: skill", 5] < 0.02 and v["day mean: skill of trend", 7] < 0.02
    elif kind == "rhythm":
        assert v["daily pattern: similarity", 1] == pytest.approx(1, abs=0.1) and v["daily pattern: similarity", 10] == pytest.approx(1, abs=0.1)
        assert hits["daily pattern: similarity", 1] == 1 and v["daily pattern: skill", 5] > 0.7 * t.possible["daily pattern: skill", 5]
        assert v["day mean: skill of trend", 7] < 0.05
    else:
        assert v["direction: similarity", 3] > 0.7 and hits["direction: similarity", 3] == 1 and v["day mean: skill of trend", 7] > 0.1  # at most 1/3: noise of days
        assert abs(v["daily pattern: similarity", 1]) < 0.15


def test_predictability_command(tmp_path, capsys):
    rng = np.random.default_rng(7)
    for s, kind in (("A", "rhythm"), ("B", "trend")):
        Z = [z.reshape(120, 2, 100) * np.array([0.01, 0.2])[:, None] for z in _song(rng, kind)]
        with open(tmp_path / jl.FILE.format(s), "wb") as f:
            pickle.dump({"omega": [z[:, 0] for z in Z], "gamma": [z[:, 1] for z in Z], "days": [20220224 + d if d < 5 else 20220301 + d - 5 for d in range(33)]}, f)
    jl.predictability(str(tmp_path), str(tmp_path / "out"), syllables="A,B", n_perm=100)
    t = pd.read_csv(tmp_path / "out" / "predictability.csv").set_index(["syllable", "what", "days"]).value
    assert t["A", "daily pattern: similarity", 1] > 0.8 > 0.4 > abs(t["B", "daily pattern: similarity", 1])
    assert (tmp_path / "out" / "predictability.svg").stat().st_size > 0 and "p values" in capsys.readouterr().out

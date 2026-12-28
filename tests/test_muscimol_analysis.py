"""within-day learning with and without muscimol (analysis_scripts/muscimol_analysis.py)"""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.io import wavfile

from analysis_scripts import muscimol_analysis as ma
from train.train import save_model

T = ma.N_POINTS


def _means(rng, shift=0.0, file_sd=0.0, n=50, per_file=5):
    """first and last n renditions, grouped in files that share some of their variation; shift in the middle of omega"""
    out = []
    for s in (0.0, shift):
        files = np.arange(n) // per_file
        X = rng.standard_normal((n, 2, 1)) * 0.5 + rng.standard_normal((n, 2, T)) * 0.5
        X = X + file_sd * rng.standard_normal((files.max() + 1, 2, 1))[files]
        X[:, 0, 40:60] += s
        out.append(ma._Mean(X, files))
    return out


def test_change_is_unbiased_whatever_the_variability():
    rng = np.random.default_rng(0)
    for file_sd in (0.0, 1.0):
        sq = [ma._size(*_means(rng, 0.0, file_sd)) for _ in range(300)]
        assert abs(np.mean(np.sign(sq) * np.square(sq))) < 0.012 * (1 + 3 * file_sd)
    sq = [ma._size(*_means(rng, 1.0), latent=0) for _ in range(100)]
    assert np.mean(np.square(sq)) == pytest.approx(0.2, abs=0.02)  # 1 SD in a fifth of the syllable


def test_file_permutation():
    rng = np.random.default_rng(0)
    p = np.array([ma._permute_files(*_means(rng, 0.0, 1.0), 99, rng)[0] for _ in range(200)])
    assert (p <= 0.05).mean() < 0.1  # renditions of a file are alike, but files are what is permuted
    p, p_time = ma._permute_files(*_means(rng, 1.5), 500, rng)
    assert p < 0.01 and (p_time[0, 42:58] < 0.05).all() and (p_time[1] > 0.05).all() and (p_time[0, :35] > 0.05).mean() > 0.9


def test_remaining():
    rng = np.random.default_rng(0)
    for kept in (0.0, 0.5, 1.0):
        r = []
        for _ in range(100):
            a, b = _means(rng, 1.0)
            r.append(ma._remaining(a, b, _means(rng, kept)[1]))
        assert np.mean(r) == pytest.approx(kept, abs=0.06)


def test_sign_flip():
    assert ma.sign_flip([1, 2, 3, 4, 5]) == 2 / 32 and ma.sign_flip([1, -1]) == 1


def _birds(rng, muscimol_learning):
    """every bird learns 0.4 SD a day along its own direction, and `muscimol_learning` times that on the muscimol day"""
    rows, X = [], []
    for bird, mday in ma.MUSCIMOL_DAY.items():
        direction = np.stack([np.sin(np.linspace(0, rng.uniform(3, 9), T) + rng.uniform(0, 6)) for _ in range(2)])
        state = 0.0
        for day in range(mday - 4, mday + 3):
            gain = 0.4 * (muscimol_learning if day == mday else 1)
            for part, s in (("first", state), ("last", state + gain)):
                noise = rng.standard_normal((50, 2, 1)) * 0.6 + rng.standard_normal((50, 2, T)) * 0.6
                along = rng.standard_normal(50) * 0.5
                X.append(100 * (noise + (s + along)[:, None, None] * direction))
                rows.append(pd.DataFrame({
                    "bird": bird, "syllable": "B", "day": day, "role": ma._role(day, mday), "part": part, "onset": 0.0,
                    "age": day + (0.4 if part == "first" else 0.8), "predicted_age": 60 + s + along + 0.3 * rng.standard_normal(50),
                    "offset": 0.1, "loudness": 0.0, "file": [f"{day}{part}{i // 4}" for i in range(50)]}))
            state += gain
    return pd.concat(rows, ignore_index=True), np.concatenate(X)


def test_learning_blocked_by_muscimol(tmp_path):
    ma.analyze_trajectories(*_birds(np.random.default_rng(1), 0.0), str(tmp_path), n_perm=200)
    t = pd.read_csv(tmp_path / "saline_vs_muscimol.csv").set_index("measure")
    for m in ("d_predicted_age", "change", "progress"):
        assert t.loc[m, "birds_lower"] == 5 and t.loc[m, "p"] == 0.0625
    assert abs(t.loc["progress", "muscimol"]) < 0.06 < 0.15 < t.loc["progress", "saline"]
    s = json.load(open(tmp_path / "summary.json"))
    assert s["agreement_with_predicted_age"]["across_days"]["corr"] > 0.5
    assert s["agreement_with_predicted_age"]["across_renditions"]["mean"] > 0.3
    r = pd.read_csv(tmp_path / "recovery.csv")
    assert r[r.changed_on == "saline"].remaining.mean() == pytest.approx(1, abs=0.3)
    assert {f.name for f in tmp_path.glob("*.svg")} == {"saline_vs_muscimol.svg", "within_syllable.svg", "by_day.svg"}


def test_no_effect_of_muscimol(tmp_path):
    rng, differences = np.random.default_rng(2), []
    for _ in range(4):
        ma.analyze_trajectories(*_birds(rng, 1.0), str(tmp_path), n_perm=20)
        t = pd.read_csv(tmp_path / "saline_vs_muscimol.csv").set_index("measure")
        differences.append(t.loc[["change", "progress"], "difference"])
    assert np.abs(np.mean(differences, axis=0)).max() < 0.05


@pytest.fixture
def muscimol_like(tmp_path, make_model, monkeypatch):
    """2 birds x 4 days x 4 files with 3 renditions each"""
    monkeypatch.setattr(ma, "MUSCIMOL_DAY", {"aa1": 82, "bb2": 82})
    sr, rng = 20000, np.random.default_rng(0)
    for bird in ma.MUSCIMOL_DAY:
        rows = []
        for day in range(80, 84):
            folder = tmp_path / "data" / bird / str(day) / "double_denoised"
            folder.mkdir(parents=True)
            for j in range(4):
                y = 0.003 * rng.standard_normal(sr)
                for k in range(3):
                    on, dur = 0.15 + 0.25 * k, rng.uniform(0.06, 0.12)
                    t = np.arange(int(dur * sr)) / sr
                    y[int(on * sr) : int(on * sr) + len(t)] += 0.3 * np.sin(2 * np.pi * (1500 + 100 * (day - 80) + 20 * j) * t)
                    rows.append({"dph": f"{day} days", "age": f"{day + 0.4 + 0.1 * j + 1e-5 * k} days", "file": f"{bird}_{day}_{j}.wav",
                                 "predictedAge": day + j + 0.1 * k, "onsetInFile": f"{on} s", "offsetInFile": f"{on + dur} s"})
                if not (day == 80 and j == 0):  # one file has no audio
                    wavfile.write(folder / f"{bird}_{day}_{j}_cleaned.wav", sr, (y * 32767).astype(np.int16))
        # not in order of time
        pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(tmp_path / "data" / bird / f"{bird}_syllB_out.csv", index=False)
        model = make_model(tau=1 / sr, n_layers=1)
        (tmp_path / f"m_{bird}").mkdir()
        save_model(model, torch.optim.Adam(model.parameters()), str(tmp_path / f"m_{bird}" / "checkpoint_1.tar"),
                   n_layers=1, d_state=4, d_conv=4, expand_factor=2)
    return tmp_path


def test_end_to_end(muscimol_like):
    out = str(muscimol_like / "out")
    ma.run(str(muscimol_like / "data"), out, str(muscimol_like / "m_"), n=4, device="cpu", n_perm=20)
    r = pd.read_csv(f"{out}/renditions.csv")
    assert len(r) == 2 * 4 * 8
    day = r[(r.bird == "aa1") & (r.day == 81)]
    np.testing.assert_allclose(day[day.part == "first"].predicted_age, [81, 81.1, 81.2, 82])
    np.testing.assert_allclose(day[day.part == "last"].predicted_age, [83.2, 84, 84.1, 84.2])
    assert r[r.day == 80].predicted_age.min() == 81  # the file without audio is left out
    d = pd.read_csv(f"{out}/results/days.csv")
    assert d.d_predicted_age[(d.day == 81)].tolist() == pytest.approx([2.55, 2.55])
    assert list(d.role[d.bird == "aa1"]) == ["before", "saline", "muscimol", "after"]
    z = np.load(f"{out}/trajectories/aa1_B.npz")
    assert z["X"].shape == (32, 2, T) and np.isfinite(z["X"]).all()
    assert -25 < z["loudness"].mean() < -5  # audio was scaled to +-1
    ma.select(str(muscimol_like / "data"), out, n=3)
    with pytest.raises(AssertionError, match="other renditions"):
        ma.analyze(out)


@pytest.mark.parametrize("extra", [0.0, 1.0])
def test_jump(tmp_path, extra):
    """a daily rhythm in all songs, steps of the same size every night, and an `extra` break on the muscimol day only"""
    rng = np.random.default_rng(5)
    rows, X = [], []
    for bird, mday in ma.MUSCIMOL_DAY.items():
        shape = lambda: np.stack([np.sin(np.linspace(0, rng.uniform(3, 9), T) + rng.uniform(0, 6)) for _ in range(2)])
        state, rhythm, broken = np.zeros((2, T)), shape(), shape()
        for day in range(mday - 3, mday + 3):
            state = state + 0.4 * shape()
            for part in ("first", "last"):
                mean = state + rhythm * (part == "last") * rng.uniform(0.9, 1.1) + extra * broken * (day == mday)
                X.append(100 * (mean + rng.standard_normal((50, 2, 1)) * 0.6 + rng.standard_normal((50, 2, T)) * 0.6))
                rows.append(pd.DataFrame({"bird": bird, "syllable": "B", "day": day, "role": ma._role(day, mday), "part": part, "onset": 0.0,
                                          "offset": 0.1, "loudness": 0.0, "file": [f"{day}{part}{i // 4}" for i in range(50)]}))
    ma.jump_trajectories(pd.concat(rows, ignore_index=True), np.concatenate(X), str(tmp_path))
    j = pd.read_csv(tmp_path / "jumps.csv")
    assert j.kind.value_counts().to_dict() == {"other": 10, "into saline": 5, "into muscimol": 5, "out of muscimol": 5}
    normal = j[j.kind.isin(["other", "into saline"])].jump
    assert 0.2 < normal.mean() < 0.5  # the step, not the rhythm of 0.7
    t = pd.read_csv(tmp_path / "jump_tests.csv").set_index("measure")
    assert t.status["jump"] == "main" and (tmp_path / "jump.svg").stat().st_size > 0
    if extra:
        assert t.birds_higher["jump"] == 5 and t.p["jump"] == 0.0625 and t.difference["jump"] > 0.25
        assert j[j.kind == "out of muscimol"].jump.mean() > normal.mean() + 0.2
    else:
        assert abs(t.difference["jump"]) < 0.1 and t.p["jump"] > 0.0625


def test_jump_variability():
    rng = np.random.default_rng(0)
    r = pd.DataFrame({"day": np.repeat([84, 85], 100), "part": np.tile(np.repeat(["first", "last"], 50), 2), "onset": 0.0, "offset": 0.1,
                      "loudness": 0.0, "file": np.arange(200) // 5, "role": np.repeat(["saline", "muscimol"], 100)})
    r = pd.concat([r[:100].assign(day=83, role="before"), r], ignore_index=True)
    X = rng.standard_normal((300, 2, T)) * np.where(r.day == 85, 0.5, 1)[:, None, None]
    j = ma._syllable_jumps(r, X).set_index("kind")
    assert j.variability["into muscimol"] / j.variability["into saline"] == pytest.approx(0.5, abs=0.03)
    assert abs(j.jump["into muscimol"]) < 0.1

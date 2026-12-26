"""caller identity decoding (analysis_scripts/marmoset_decoding.py)"""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.io import wavfile

from analysis_scripts import group_decoding as gd, marmoset_decoding as md
from train.train import save_model


def test_usable_calls():
    n = {("a", "s1"): 9, ("a", "s2"): 9, ("a", "s3"): 2, ("b", "s1"): 30, ("c", "s1"): 6, ("c", "s2"): 6}
    calls = pd.DataFrame([k for k, v in n.items() for _ in range(v)], columns=["marmoset", "session"])
    use = md._usable(calls, np.ones(len(calls), bool), min_calls=15, min_calls_per_session=5)
    # b has one session, c too few calls, and session 3 of a too few
    assert set(map(tuple, calls[use].to_numpy())) == {("a", "s1"), ("a", "s2")}


def test_holm():
    np.testing.assert_allclose(md.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(md.holm([0.9, 0.6]), [1, 1])


@pytest.fixture
def marmoset_like(tmp_path, make_model):
    """2 marmosets x 3 sessions; long 'phee' calls that differ in pitch, and short 'tsik' calls"""
    sr, rng = 40000, np.random.default_rng(0)
    for m, name in enumerate(("aa", "bb")):
        for s in range(3):
            wav_dir = tmp_path / "data" / name / "vocs" / f"s{s}" / "wavfiles"
            (wav_dir / "double_denoised").mkdir(parents=True)
            for call, durs in (("phee", (0.12, 0.3)), ("tsik", (0.055, 0.08))):
                for j in range(2):  # 2 files with 3 calls each
                    y, onoffs, t0 = 0.003 * rng.standard_normal(int(1.7 * sr)), [], 0.15
                    for _ in range(3):
                        dur = rng.uniform(*durs)
                        t = np.arange(int(dur * sr)) / sr
                        f = 5000 * (1 + 0.5 * m) * (1 + 0.05 * np.sin(2 * np.pi * 30 * t))
                        y[int(t0 * sr) : int(t0 * sr) + len(t)] += 0.3 * np.sin(2 * np.pi * np.cumsum(f) / sr)
                        onoffs.append((t0, t0 + dur))
                        t0 += dur + 0.2
                    wavfile.write(wav_dir / "double_denoised" / f"{j}_{call}_cleaned.wav", sr, (y * 32767).astype(np.int16))
                    np.savetxt(wav_dir / f"{j}_{call}.txt", onoffs)
    model = make_model(tau=1 / sr, n_layers=1)
    (tmp_path / "model").mkdir()
    save_model(model, torch.optim.Adam(model.parameters()), str(tmp_path / "model" / "checkpoint_1.tar"),
               n_layers=1, d_state=4, d_conv=4, expand_factor=2)
    return tmp_path


def test_end_to_end(marmoset_like):
    out = str(marmoset_like / "out")
    md.sessions(str(marmoset_like / "data"), out)
    calls = pd.read_csv(f"{out}/calls.csv")
    assert len(calls) == 72 and set(calls.call_type) == {"phee", "tsik"} and calls.bg_onset.notna().all()
    md.embed(out, str(marmoset_like / "model"), device="cpu")
    md.baselines(out, n_jobs=1)
    md.decode(out, representations="ouro,pitch,acoustic,weights_resid,background,duration", min_calls=10, n_perm=20,
              n_jobs=1)
    t = pd.read_csv(f"{out}/decode/by_call_type.csv").set_index(["call_type", "representation"])
    assert t.loc["phee"].window_ms.eq(100).all() and t.loc["tsik"].window_ms.eq(50).all()
    assert (t.loc[(slice(None), "pitch"), "accuracy"] > 0.95).all()
    assert (t.n_sessions == 6).all() and (t.n_folds == 3).all() and (t.p_holm >= t.p).all()
    s = json.load(open(f"{out}/decode/summary.json"))["call_types"]
    assert s["phee"]["sessions_per_marmoset"] == {"aa": 3, "bb": 3}
    for name in ("by_call_type.svg", "phee/modulation_spectra.svg", "tsik/decoding.svg"):
        assert (marmoset_like / "out" / "decode" / name).is_file()


def test_length_alone_does_not_identify_an_animal():
    """the same noise in calls of two lengths: whole-call FFTs, used before, told these apart perfectly"""
    rng = np.random.default_rng(0)
    label = np.repeat([0, 1], 4)
    group = np.repeat(np.arange(8), 60)
    lengths = np.where(label[group] == 0, rng.integers(110, 300, len(group)), rng.integers(600, 1200, len(group)))
    X = np.stack([gd.trajectory_features(rng.standard_normal(n), window=100) for n in lengths])
    acc = gd.accuracy(gd.decode_groups(gd._reduce(X, 10), group, label, 4, 5, 0)[0], label)
    assert 0.4 < acc < 0.6, acc

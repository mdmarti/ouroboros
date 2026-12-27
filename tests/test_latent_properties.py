"""what omega, gamma and the weights measure (analysis_scripts/latent_properties.py)"""

import json

import numpy as np
import pandas as pd
import pytest

from analysis_scripts import latent_properties as lp
from analysis_scripts.group_decoding import pitch_ridge

TAU = 8e-6


def _smooth(n, rng, width=8):
    return np.convolve(rng.standard_normal(n + 6 * width), np.hanning(width) / np.sqrt(width), "same")[3 * width : -3 * width]


def _calls(rng, gamma_is_noise=False):
    trajs, sessions = [], []
    for s in range(5):
        offset = rng.normal(0, 3)  # recordings differ a lot, in gamma only
        for _ in range(40):
            n = rng.integers(40, 150)
            pitch, level, flat = np.exp(8.5 + 0.2 * _smooth(n, rng)), _smooth(n, rng), _smooth(n, rng)
            gamma = _smooth(n, rng) * 1e-3 if gamma_is_noise else -2 * TAU * np.gradient(level) / 1e-3
            gamma = gamma + rng.normal(0, 0.2 * gamma.std(), n) + offset
            weights = np.stack([np.zeros(n), flat + 0.3 * rng.standard_normal(n), _smooth(n, rng), _smooth(n, rng)], 1)
            trajs.append({"pitch": pitch, "power": np.exp(2 * level), "flatness": flat, "omega": pitch * 1.01, "gamma": gamma,
                          "weights": weights, "voiced": np.ones(n, bool), "tau": TAU})
            sessions.append(f"rec{s}")
    return trajs, sessions


def _run(tmp_path, **kw):
    trajs, sessions = _calls(np.random.default_rng(0), **kw)
    lp.explain_latents(trajs, sessions, str(tmp_path), n_shifts=40)
    return (pd.read_csv(tmp_path / "explained.csv").set_index(["latent", "property"]),
            json.load(open(tmp_path / "summary.json")))


def test_latents_that_follow_the_oscillator(tmp_path):
    t, s = _run(tmp_path)
    assert t.loc[("omega", "pitch"), "alone"] > 0.95 and abs(t.loc[("omega", "amplitude"), "alone"]) < 0.05
    assert t.loc[("gamma", "amplitude"), "alone"] > 0.8 and abs(t.loc[("gamma", "pitch"), "alone"]) < 0.05
    assert t.loc[("gamma", "amplitude"), "unique"] > 0.8
    assert t.loc[("gamma", "amplitude"), "p"] == pytest.approx(1 / 41)
    assert t.loc[("weights", "shape"), "alone"] == pytest.approx(0.3, abs=0.06)  # one of the 3 that vary
    for identity in s["identities"].values():
        assert identity["corr"] > 0.9 and identity["slope_of_latent_on_prediction"] == pytest.approx(1, abs=0.05)
    assert all(p["recordings_as_predicted"] == "5 of 5" for p in s["predictions"].values())
    w = pd.read_csv(tmp_path / "weights.csv")
    assert list(zip(w.y_power, w.dy_power)) == [(0, 1), (1, 0), (1, 1)] and w["shape"].idxmax() == 0


def test_a_smooth_but_unrelated_gamma_is_not_explained(tmp_path):
    t, _ = _run(tmp_path, gamma_is_noise=True)
    assert (t.loc["gamma", "alone"] < 0.02).all() and t.loc[("gamma", "all"), "p"] > 0.05


def test_amplitude_and_flatness_are_measured_correctly():
    sr, rng = 125000, np.random.default_rng(0)
    t = np.arange(int(0.05 * sr)) / sr
    gamma = 6e-4  # this oscillator's amplitude decays as exp(-gamma t / 2 tau)
    tone = np.exp(-gamma * t / (2 * TAU)) * np.sin(2 * np.pi * 8000 * t)
    centers = np.arange(1000, len(t) - 1000, 125)
    _, power, flat = pitch_ridge(tone, centers, sr, 500, 60000)
    np.testing.assert_allclose(-2 * TAU * np.gradient(0.5 * np.log(power)) / 1e-3, gamma, rtol=0.02)
    _, _, flat_noise = pitch_ridge(rng.standard_normal(len(t)), centers, sr, 500, 60000)
    assert flat.max() < -5 < -1 < flat_noise.mean()

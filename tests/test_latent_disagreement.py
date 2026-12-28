"""why latents differ between models (analysis_scripts/latent_disagreement.py), with planted reasons"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from analysis_scripts import latent_disagreement as ld
from train.train import save_model
from utils import deriv_approx_dy

N, FRAMES, CHUNKS = 100, 30, 20
MANIFEST = [{"name": f"K2_lam1.2_seed{s}", "seed": s, "n_kernels": 2, "lambda": 1.2} for s in (1, 2)]


def _slow(rng, sd):
    """one value per frame, held for the frame"""
    return np.repeat(sd * rng.standard_normal((CHUNKS, FRAMES)), N, axis=1)


def _tables(models, y, v, loud_db=25):
    measures = {}
    for m, (w2, gamma, g) in zip(MANIFEST, models):
        terms = {"omega": w2 * y, "gamma": gamma * v, "nonlinearity": g}
        k = ld.frame_measures(terms, {"omega": np.sqrt(w2), "gamma": gamma}, y, v, N)
        for t, x in {**terms, "total": sum(terms.values())}.items():
            k["power_" + t] = (x.reshape(CHUNKS, FRAMES, N) ** 2).mean(2)
        measures[m["name"]] = k
    first = measures[MANIFEST[0]["name"]]
    data = {"omega_data": first["omega_total"], "gamma_data": first["gamma_total"]}
    agreement, by_level, shares, per_model, _ = ld.analyze(y, measures, data, MANIFEST, N, loud_db)
    return (agreement.set_index(["measure", "frames"]).r_pooled, by_level,
            shares.set_index(["latent", "due_to"]).share, per_model)


@pytest.fixture
def sound():
    phase = 2 * np.pi * 5 * np.arange(N * FRAMES) / N  # 5 cycles per frame
    return np.tile(np.cos(phase), (CHUNKS, 1)), np.tile(-np.sin(phase), (CHUNKS, 1)), phase


def test_nonlinearity_takes_over_omega(sound):
    y, v, _ = sound
    rng = np.random.default_rng(0)
    w2, moved, gamma = 5 + _slow(rng, 0.3), _slow(rng, 0.6), _slow(rng, 0.2)
    r, _, share, _ = _tables([(w2, gamma, 0 * y), (w2 - moved, gamma, moved * 4 / 3 * y**3)], y, v)  # y^3 is 3/4 y + 3rd harmonic
    assert r["omega_total", "loud"] > 0.99 and r["omega", "loud"] < 0.7 and r["gamma", "loud"] > 0.99
    assert share["omega", "nonlinearity"] == pytest.approx(1, abs=0.02) and share["omega", "total"] == pytest.approx(0, abs=0.02)


def test_omega_within_a_cycle_takes_over_gamma(sound):
    y, v, phase = sound
    rng = np.random.default_rng(1)
    w2, gamma = 5 + _slow(rng, 0.3), _slow(rng, 0.2)
    r, _, share, _ = _tables([(w2, gamma, 0 * y), (w2 - 2 * gamma * np.sin(2 * phase), 0.01 * gamma[::-1], 0 * y)], y, v)
    assert r["gamma_total", "loud"] > 0.99 and r["gamma", "loud"] < 0.3
    assert share["gamma", "omega"] == pytest.approx(1, abs=0.05)


def test_quiet_frames_and_fit(sound):
    y, v, _ = sound
    rng = np.random.default_rng(2)
    quiet = np.repeat(np.arange(FRAMES) % 2 == 1, N)
    y, v = np.where(quiet, 0.02 * y, y), np.where(quiet, 0.02 * v, v)  # -34 dB
    w2, gamma = 5 + _slow(rng, 0.3), _slow(rng, 0.2)
    r, by_level, share, _ = _tables([(w2, gamma, 0 * y), (w2 + quiet * _slow(rng, 1), gamma, 0 * y)], y, v)
    assert r["omega", "loud"] > 0.99 and r["omega", "all"] < 0.8
    level = by_level[by_level.measure == "omega"].set_index("db_below_loudest").r_pooled
    assert level["0-10"] > 0.99 and level["30-40"] < 0.7
    # models that describe the sound differently
    r, _, share, _ = _tables([(w2, gamma, 0 * y), (w2 + _slow(rng, 0.5), gamma, 0 * y)], y, v)
    assert share["omega", "total"] == pytest.approx(1) and r["omega_total", "loud"] < 0.8


def test_run(tmp_path, make_model, capsys):
    rng, dt = np.random.default_rng(0), 1 / 20000
    t = np.arange(3000) * dt
    holdout = np.stack([0.3 * np.sin(2 * np.pi * f * t) * np.hanning(len(t)) + 0.002 * rng.standard_normal(len(t))
                        for f in rng.uniform(800, 2500, 7)])[..., None]
    np.save(tmp_path / "holdout.npy", holdout)
    manifest = []
    for name, seed, lam in (("K4_lam1.2_seed1", 1, 1.2), ("K4_lam1.2_seed2", 2, 1.2), ("K4_lam1.2_seed3", 3, 1.2), ("K4_lam1.4_seed1", 1, 1.4)):
        torch.manual_seed(seed + int(100 * lam))
        model = make_model()
        (tmp_path / name).mkdir()
        save_model(model, torch.optim.Adam(model.parameters()), str(tmp_path / name / "checkpoint_1.tar"),
                   n_layers=2, d_state=4, d_conv=4, expand_factor=2)
        manifest.append({"name": name, "seed": seed, "n_kernels": 4, "lambda": lam, "dt": dt, "sr": 20000})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    ld.run(str(tmp_path), batch_size=3, device="cpu")
    out = tmp_path / "disagreement"
    share = pd.read_csv(out / "compensation.csv")
    assert np.allclose(share.groupby(["model_a", "model_b", "latent"]).share.sum(), 1)
    assert set(share.kind) == {"seed", "lambda"} and (out / "disagreement.svg").stat().st_size > 0
    assert "made up by" in capsys.readouterr().out

    # the three terms are those of the model itself
    y = holdout[..., 0]
    m, tau = ld._run_model(str(tmp_path / "K4_lam1.2_seed1"), y, deriv_approx_dy(holdout)[..., 0], dt, 100, 3, "cpu")
    model = ld.load_model(str(tmp_path / "K4_lam1.2_seed1"), device="cpu")[0]
    with torch.no_grad():
        yhat = model(torch.from_numpy(holdout).float(), torch.from_numpy(deriv_approx_dy(holdout)).float(), dt)[0][..., 0].double().numpy()
    a, b = ld._project(-yhat, y, deriv_approx_dy(holdout)[..., 0] * tau / dt, 100)
    assert np.allclose(a, m["y_total"], rtol=1e-3, atol=1e-4) and np.allclose(b, m["v_total"], rtol=1e-3, atol=1e-4)

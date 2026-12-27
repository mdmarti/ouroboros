"""model lookup (analysis_scripts/common.py) and the seed robustness analysis (analysis_scripts/robustness_experiments.py)"""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.io import savemat, wavfile

from analysis_scripts import robustness_experiments as rob
from analysis_scripts.common import find_best_checkpoint_dir, load_best_model
from train.train import save_model


def _save(model, folder, epoch=3):
    folder.mkdir(parents=True)
    save_model(model, torch.optim.Adam(model.parameters()), str(folder / f"checkpoint_{epoch}.tar"),
               n_layers=2, d_state=4, d_conv=4, expand_factor=2)


def test_load_best_model(tmp_path, make_model):
    for lam in (1.01, 1.25):
        _save(make_model(), tmp_path / "cv" / f"kernelborous_poly_end_to_end_lambda_{lam}")
    _save(make_model(), tmp_path / "plain")
    pd.DataFrame({"lambdas": [1.01, 1.25], "test MSE": [0.5, 0.9]}).to_csv(tmp_path / "cv" / "cv_errs.csv")
    best = str(tmp_path / "cv" / "kernelborous_poly_end_to_end_lambda_1.25")
    assert find_best_checkpoint_dir(str(tmp_path / "cv")) == (best, 1.25)
    assert find_best_checkpoint_dir(best) == (best, 1.25)  # a single model's folder
    assert find_best_checkpoint_dir(best + "/")[1] == 1.25
    for folder, lam in ((tmp_path / "cv", 1.25), (tmp_path / "plain", None)):
        model, found = load_best_model(str(folder), device="cpu")
        assert isinstance(model, torch.nn.Module) and found == lam


@pytest.fixture
def budgie_like(tmp_path):
    """one recording with a budgie-style segment file name, and spikes"""
    sr, rng = 20000, np.random.default_rng(0)
    y, onoffs = 0.002 * rng.standard_normal(6 * sr), []
    for i in range(10):
        on = 0.2 + 0.55 * i
        t = np.arange(int(0.2 * sr)) / sr
        y[int(on * sr) : int(on * sr) + len(t)] += 0.3 * np.sin(2 * np.pi * (1500 + 100 * i) * t) * np.hanning(len(t))
        onoffs.append((on, on + 0.2))
    wavfile.write(tmp_path / "bird_Vocal_cleaned.wav", sr, y.astype(np.float32))
    np.savetxt(tmp_path / "bird_VocalizationTimestamp.txt", onoffs)
    spikes = np.empty((1, 3), dtype=object)
    for i in range(3):
        spikes[0, i] = np.sort(rng.uniform(0, 6, 300))
    savemat(tmp_path / "spikes.mat", {"spikeTimes": spikes})
    return str(tmp_path)


ARGS = dict(audio_id="_cleaned.wav", seg_id="izationTimestamp.txt", context_len=0.05, n_holdout=6, n_kernels=2,
            lambdas=1.2, n_layers=1, expand_factor=2, batch_size=8, save_freq=1, device="cpu")


def test_run_resumes_and_compares(budgie_like, tmp_path, monkeypatch):
    save = tmp_path / "out"
    rob.run(budgie_like, budgie_like, str(save), data_dir=budgie_like, n_runs=1, seeds="1,2", alt_n_kernels="3",
            alt_lambdas="1.4", n_epochs=2, **ARGS)
    names = [m["name"] for m in json.load(open(save / "manifest.json"))]
    assert names == ["K2_lam1.2_seed1", "K2_lam1.2_seed2", "K3_lam1.2_seed1", "K2_lam1.4_seed1"]
    lat = pd.read_csv(save / "latent_correlations.csv")
    assert lat.groupby("kind").size().to_dict() == {"seed": 2, "n_kernels": 2, "lambda": 2}
    phys = pd.read_csv(save / "physiology_r2.csv")
    assert len(phys) == 8 and phys.real.notna().all()

    # more epochs: continues from the checkpoints, with the penalty's lambda restored
    calls = []
    real_train = rob.train
    monkeypatch.setattr(rob, "train", lambda model, *a, **k: calls.append((k["start_epoch"], model.kernel.lam))
                        or real_train(model, *a, **k))
    rob.train_models(budgie_like, budgie_like, str(save), seeds="1", n_epochs=4, **ARGS)
    assert calls == [(3, 1.2)]
    rob.train_models(budgie_like, budgie_like, str(save), seeds="1", n_epochs=4, **ARGS)
    assert len(calls) == 1  # nothing left to do
    with pytest.raises(AssertionError, match="changed"):
        rob.train_models(budgie_like, budgie_like, str(save), seeds="1", n_epochs=4, **{**ARGS, "context_len": 0.04})


def test_settings_come_from_the_reference_model(tmp_path, make_model):
    folder = tmp_path / "x_lambda_1.3"
    _save(make_model(), folder, epoch=7)
    ref = rob._reference_settings(str(folder))
    assert (ref["n_kernels"], ref["lambdas"], ref["n_epochs"], ref["n_layers"], ref["expand_factor"]) == (4, 1.3, 7, 2, 2)


def test_concordance_drops_for_a_rescaled_latent():
    a = np.random.default_rng(0).standard_normal(500)
    (r, ccc), = rob._agreement([a], [3 * a + 1])
    assert r == pytest.approx(1) and ccc < 0.7

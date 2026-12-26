"""
Robustness of the learned latents (omega, gamma) to random seed, polynomial order K and regularization lambda.

Ported from scripts/assess_consistency.py (which trained `n_models` models and compared R^2, and whose
imports no longer exist) to the current model API, and extended to compare the latents themselves,
which is what the identifiability argument needs. Plan item A5.

    1. train:      train one model per seed at the base (K, lambda), then, with the first seed only, one model
                   for every alternative K and every alternative lambda (one changed at a time). All models use
                   the same pool of audio; a fixed hold-out set is removed first, so no model has seen it. Seeds
                   change the train/val/test split and the initialization. Models land in
                   SAVE/K{K}_lam{lambda}_seed{seed} and SAVE/manifest.json lists the finished ones.
    2. compare:    on the shared hold-out set, each model's R^2 for the second derivative, and the per-chunk
                   agreement of omega and gamma between pairs of models that differ only in seed, K or lambda.
                   Agreement is Pearson's r, and Lin's concordance (CCC), which unlike r also drops if one
                   model's latent is an offset or rescaled copy of the other's
                   -> SAVE/model_r2.csv, SAVE/latent_correlations.csv, SAVE/summary.json, figures
    3. physiology: (budgie) rerun the spike regression of `budgie_spike_regression.py` on every model's latents
                   -> SAVE/physiology/<model>/ouro/, SAVE/physiology_r2.csv/.json/.svg

`run` does all three (physiology only if --data-dir is given). It can be stopped and restarted with the same
command: finished models are skipped and an interrupted one continues from its last checkpoint.

    python -m analysis_scripts.robustness_experiments run \
        --audio-dir DATA/Budgie --seg-dir DATA/Budgie --audio-id _cleaned.wav --seg-id izationTimestamp.txt \
        --reference-model MODELS/budgies --max-vocs 3000 --n-holdout 300 --seeds 1,2,3 \
        --data-dir DATA/Budgie --save-dir SAVE        # [--alt-n-kernels 5,15 --alt-lambdas 1.01,1.3]

    python -m analysis_scripts.robustness_experiments compare --save-dir SAVE   # [--model-path EARLIER_SAVE_DIR]
    python -m analysis_scripts.robustness_experiments physiology --data-dir DATA/Budgie --save-dir SAVE

Notes
-----
    - unlike `model_cv_lambdas`, each model here is trained at a single, given lambda (not cross-validated
      over lambda), so that seeds and hyperparameters can be compared directly
    - comparison of omega/gamma between models only makes sense for models trained on the same audio
    - --reference-model copies K, lambda, the architecture, tau and the number of epochs from a trained model (the
      one in the paper), so the seeds test that model's settings. Anything passed explicitly wins
    - segment files are <audio file name without audio-id><seg-id>
    - models from different seeds with the same split seed would differ only in initialization; here the split
      seed and the initialization seed are the same number
"""

import glob
import itertools
import json
import os
import random
from itertools import combinations

import fire
import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from analysis_scripts import budgie_spike_regression
from analysis_scripts.common import (
    embed_vocalizations, find_best_checkpoint_dir, format_axis, plt, resolve_model_path,
)
from data.data_utils import aud_neur_ds, get_loaders
from data.load_data import get_audio_training
from model.kernels import fullPolyModule
from model.model import Ouroboros
from train.eval import eval_model_error
from train.train import load_model, save_model, train
from utils import sse
from visualization.model_vis import loss_plot

# visualization.model_vis turns on LaTeX rendering at import; mathtext is enough here and needs no LaTeX install
plt.rcParams["text.usetex"] = False


def _as_list(x, cast):
    if x is None or x == "":
        return []
    if isinstance(x, (list, tuple)):
        return [cast(v) for v in x]
    return [cast(v) for v in str(x).split(",")]


def _model_name(k, lam, seed):
    return f"K{k}_lam{lam}_seed{seed}"


def _reference_settings(reference_model):
    """K, lambda, architecture, tau and number of epochs of a trained model"""
    path, lam = find_best_checkpoint_dir(resolve_model_path(reference_model))
    model, _, _, epoch = load_model(path, device="cpu")
    cfg = model.omega_mamba.config
    return {"n_kernels": model.kernel.nTerms, "lambdas": lam, "n_epochs": epoch, "tau": model.tau,
            "n_layers": cfg.n_layers, "d_state": cfg.d_state, "d_conv": cfg.d_conv,
            "expand_factor": cfg.expand_factor}


def train_single(
    dls, dt, lam, n_kernels, model_path, n_epochs=100, lr=1e-3,
    expand_factor=10, n_layers=4, d_state=1, d_conv=4, tau=None, smooth_len=0.001,
    save_freq=5, device="cuda",
):
    """
    trains one model at a fixed lambda; mirrors the inner loop of `model_cv_lambdas`. Continues from the last
    checkpoint in `model_path`, if there is one
    """
    start_epoch = 0
    if glob.glob(os.path.join(model_path, "*.tar")):
        model, opt, _, last_epoch = load_model(model_path, device=device)
        model.kernel.lam = lam  # not stored in checkpoints: models load with lam=1
        start_epoch = last_epoch + 1
        print(f"continuing from epoch {start_epoch}")
    else:
        kernel = fullPolyModule(nTerms=n_kernels, device=device, x_dim=1, z_dim=2,
                                activation=lambda x: x, lam=lam)
        model = Ouroboros(d_data=1, n_layers=n_layers, d_state=d_state, d_conv=d_conv,
                          expand_factor=expand_factor, tau=tau or dt, smooth_len=smooth_len,
                          kernel=kernel, device=device)
        opt = Adam(model.parameters(), lr=lr)
    if start_epoch >= n_epochs:
        return model
    sched = ReduceLROnPlateau(opt, factor=0.5, patience=max(n_epochs // 25, 2), min_lr=1e-10)
    info = {"n layers": n_layers, "d state": d_state, "d conv": d_conv,
            "expand factor": expand_factor}
    tl, vl, model, opt = train(
        model, opt, loss_fn=lambda y, yhat: sse(yhat, y, reduction="mean"),
        loaders=dls, scheduler=sched, nEpochs=n_epochs, val_freq=1, runDir=model_path,
        dt=dt, vis_freq=0,  # `train`'s diagnostic figures (one every few batches) would take much of the run time
        smoothing=False, reg_weights=True,
        start_epoch=start_epoch, save_freq=save_freq, model_info=info,
    )
    loss_plot(tl, vl, save_loc=model_path, show=False)
    save_model(model, opt, os.path.join(model_path, f"checkpoint_{n_epochs}.tar"),
               n_layers=n_layers, d_state=d_state, expand_factor=expand_factor, d_conv=d_conv)
    return model


def _load_pool(audio_dir, seg_dir, audio_id, seg_id, context_len, max_vocs, n_holdout, holdout_seed):
    rng = np.random.default_rng(holdout_seed)
    audio_files = sorted(glob.glob(os.path.join(audio_dir, "*" + audio_id)))  # sorted: same pool on every restart
    audio_files = [audio_files[i] for i in rng.permutation(len(audio_files))]
    seg_files = [os.path.join(seg_dir, os.path.basename(a)[: -len(audio_id)] + seg_id) for a in audio_files]
    assert audio_files, f"no *{audio_id} files in {audio_dir}"
    assert any(map(os.path.isfile, seg_files)), f"no segment files: looked for e.g. {seg_files[0]}; check --seg-id"
    chunks, sr = get_audio_training(audio_files, seg_files, max_vocs=max_vocs, context_len=context_len, extend=True)
    assert len(chunks) > n_holdout, f"only {len(chunks)} chunks, but --n-holdout is {n_holdout}"
    chunks = np.stack(chunks, axis=0)
    order = rng.permutation(len(chunks))
    holdout, pool = chunks[order[:n_holdout]], chunks[order[n_holdout:]]
    return pool, holdout, sr


def train_models(
    audio_dir, seg_dir, save_dir, reference_model="", seeds="1,2,3", n_kernels="", lambdas="",
    alt_n_kernels="", alt_lambdas="", audio_id=".wav", seg_id=".txt", context_len=0.15, max_vocs=5000,
    n_holdout=500, holdout_seed=0, n_epochs=0, lr=1e-3, batch_size=32, expand_factor=0, n_layers=0,
    save_freq=5, device="cuda",
):
    """
    trains a model for every combination of `seeds`, `n_kernels` and `lambdas` (comma separated), and then, with
    the first seed, for every K in `alt_n_kernels` and every lambda in `alt_lambdas` (the other one at its base value).
    Settings left at 0 / "" come from `reference_model` if given, else K=10, lambda=1.5, 100 epochs, 4 layers,
    expansion factor 10.
    """
    os.makedirs(save_dir, exist_ok=True)
    ref = {"n_kernels": 10, "lambdas": 1.5, "n_epochs": 100, "tau": None, "n_layers": 4, "d_state": 1,
           "d_conv": 4, "expand_factor": 10}
    if reference_model:
        ref = _reference_settings(reference_model)
    n_epochs = n_epochs or ref["n_epochs"]
    arch = {"n_layers": n_layers or ref["n_layers"], "expand_factor": expand_factor or ref["expand_factor"],
            "d_state": ref["d_state"], "d_conv": ref["d_conv"], "tau": ref["tau"]}
    seeds = _as_list(seeds, int)
    assert lambdas or ref["lambdas"], "the reference model's folder name does not give its lambda; pass --lambdas"
    ks = _as_list(n_kernels, int) or [ref["n_kernels"]]
    lams = _as_list(lambdas, float) or [ref["lambdas"]]
    configs = [(s, k, lam) for k, lam, s in itertools.product(ks, lams, seeds)]
    configs += [(seeds[0], k, lams[0]) for k in _as_list(alt_n_kernels, int)]
    configs += [(seeds[0], ks[0], lam) for lam in _as_list(alt_lambdas, float)]
    configs = list(dict.fromkeys(configs))
    print(f"{len(configs)} models, {n_epochs} epochs each, {arch}: {[_model_name(k, l, s) for s, k, l in configs]}")

    pool, holdout, sr = _load_pool(audio_dir, seg_dir, audio_id, seg_id, context_len, max_vocs,
                                   n_holdout, holdout_seed)
    dt = 1 / sr
    holdout_path = os.path.join(save_dir, "holdout.npy")
    if os.path.isfile(holdout_path):
        assert np.array_equal(np.load(holdout_path), holdout), (
            f"the audio or data settings changed since the models in {save_dir} were trained; use a new --save-dir")
    np.save(holdout_path, holdout)
    print(f"{len(pool)} chunks to split into train/val/test, {len(holdout)} hold-out chunks, sr={sr}")

    manifest_path = os.path.join(save_dir, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.isfile(manifest_path) else []
    manifest = [m for m in manifest if os.path.isdir(os.path.join(save_dir, m["name"]))]

    for seed, k, lam in configs:
        name = _model_name(k, lam, seed)
        if any(m["name"] == name and m["n_epochs"] >= n_epochs for m in manifest):
            print(f"{name}: already trained, skipping")
            continue
        print(f"=== training {name}")
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        dls = get_loaders(pool, num_workers=min(4, os.cpu_count() or 1), batch_size=batch_size, train_size=0.6,
                          cv=True, seed=seed, dt=dt)
        model = train_single(dls, dt, lam, k, os.path.join(save_dir, name), n_epochs=n_epochs,
                             lr=lr, save_freq=save_freq, device=device, **arch)
        manifest = [m for m in manifest if m["name"] != name]
        manifest.append({"name": name, "seed": seed, "n_kernels": k, "lambda": lam,
                         "n_epochs": n_epochs, "sr": sr, "dt": dt})
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        del model, dls
        torch.cuda.empty_cache()


def _agreement(a_list, b_list):
    """per-chunk Pearson correlation and concordance correlation coefficient"""
    out = []
    for a, b in zip(a_list, b_list):
        if np.std(a) > 0 and np.std(b) > 0:
            cov = np.mean((a - a.mean()) * (b - b.mean()))
            out.append((cov / (a.std() * b.std()),
                        2 * cov / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)))
    return np.array(out).reshape(-1, 2)


def _differs_only_in(a, b):
    """'seed', 'n_kernels' or 'lambda' if that is the one setting two models differ in, else None"""
    diff = [k for k in ("seed", "n_kernels", "lambda") if a[k] != b[k]]
    return diff[0] if len(diff) == 1 else None


def compare(save_dir, model_path="", smooth_len_s=0.005, device="cuda"):
    """
    R^2 and latent agreement between all models on the shared hold-out set. The models are the ones `train`
    saved in `save_dir`, unless `model_path` points to the folder of an earlier `train` run (the one holding
    `manifest.json` and `holdout.npy`); results are written to `save_dir` either way.
    """
    os.makedirs(save_dir, exist_ok=True)
    model_path = resolve_model_path(model_path, save_dir)
    manifest = json.load(open(os.path.join(model_path, "manifest.json")))
    holdout = np.load(os.path.join(model_path, "holdout.npy"))
    dt, sr = manifest[0]["dt"], manifest[0]["sr"]
    dl = DataLoader(aud_neur_ds(holdout), batch_size=32, shuffle=False)
    dls = {"train": dl, "val": dl, "test": dl}

    r2_rows, latents = [], {}
    for m in manifest:
        model, *_ = load_model(os.path.join(model_path, m["name"]), device=device)
        model.eval()
        with torch.no_grad():
            _, _, (_, r2s) = eval_model_error(dls, model, dt=dt)
        r2s = np.asarray(r2s).ravel()
        r2_rows.append({**m, "r2_median": float(np.median(r2s)), "r2_mean": float(np.mean(r2s))})
        omegas, gammas = embed_vocalizations(model, [h[None] for h in holdout], sr,
                                             smooth_len_s, max_len_t=4,
                                             desc=f"embedding {m['name']}")
        latents[m["name"]] = {"omega": omegas, "gamma": gammas}
        print(f"{m['name']}: median R2 {r2_rows[-1]['r2_median']:.3f}")
        del model
        torch.cuda.empty_cache()

    pd.DataFrame(r2_rows).to_csv(os.path.join(save_dir, "model_r2.csv"), index=False)

    rows = []
    for a, b in combinations(manifest, 2):
        kind = _differs_only_in(a, b)
        if kind is None:
            continue
        for key in ("omega", "gamma"):
            ag = _agreement(latents[a["name"]][key], latents[b["name"]][key])
            q25, med, q75 = np.percentile(ag[:, 0], [25, 50, 75]) if len(ag) else [np.nan] * 3
            rows.append({"kind": kind, "latent": key, "model_a": a["name"], "model_b": b["name"],
                         "median_corr": med, "q25": q25, "q75": q75,
                         "median_ccc": np.median(ag[:, 1]) if len(ag) else np.nan, "n_chunks": len(ag)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(save_dir, "latent_correlations.csv"), index=False)

    summary = {"model_r2": {r["name"]: r["r2_median"] for r in r2_rows}}
    if len(df):
        summary["latent_agreement"] = {
            f"{kind}/{key}": {"median_of_pairs": float(g.median_corr.median()),
                              "min": float(g.median_corr.min()),
                              "median_ccc_of_pairs": float(g.median_ccc.median()), "n_pairs": int(len(g))}
            for (kind, key), g in df.groupby(["kind", "latent"])
        }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([r["name"] for r in r2_rows], [r["r2_median"] for r in r2_rows], color="tab:blue")
    ax.tick_params(axis="x", rotation=90)
    format_axis(ax, ylabel=r"Hold-out $R^2$ (median over chunks)")
    fig.savefig(os.path.join(save_dir, "model_r2.svg"), transparent=True, bbox_inches="tight")
    plt.close(fig)

    if len(df):
        groups = [(f"{k}\n{lat}", g.median_corr.to_numpy()) for (k, lat), g in df.groupby(["kind", "latent"])]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.boxplot([v for _, v in groups], tick_labels=[l for l, _ in groups])
        format_axis(ax, ylabel="Median per-chunk correlation between models")
        ax.set_ylim(min(0, np.nanmin(df.median_corr)), 1)
        fig.savefig(os.path.join(save_dir, "latent_agreement.svg"), transparent=True, bbox_inches="tight")
        plt.close(fig)


def physiology(data_dir, save_dir, model_path="", n_runs=10, k_folds=5, split_by="timepoint", device="cuda"):
    """
    how well spikes predict omega and gamma, for every model: `budgie_spike_regression run --regressor ouro` with
    the same spike designs, folds and nulls for each, so that only the model differs. Keep `n_runs`, `k_folds` and
    `split_by` as in the main analysis for the numbers to be comparable with it. Finished models are not rerun.
    """
    model_path = resolve_model_path(model_path, save_dir)
    manifest = json.load(open(os.path.join(model_path, "manifest.json")))
    settings = {"n_runs": n_runs, "k_folds": k_folds, "split_by": split_by}
    rows = []
    for m in manifest:
        out_dir = os.path.join(save_dir, "physiology", m["name"])
        summary_path = os.path.join(out_dir, "ouro", "summary.json")
        done = os.path.isfile(summary_path)
        if done:
            old = json.load(open(summary_path))
            done = all(old[k] == v for k, v in settings.items())
        if not done:
            print(f"=== spike regression, {m['name']}")
            budgie_spike_regression.run(data_dir, out_dir, regressor="ouro", device=device,
                                        model_path=os.path.join(model_path, m["name"]), **settings)
        for target, conds in json.load(open(summary_path))["test_r2"].items():
            rows.append({**{k: m[k] for k in ("name", "seed", "n_kernels", "lambda")}, "latent": target,
                         "q25": conds["real"]["iqr"][0], "q75": conds["real"]["iqr"][1],
                         **{c.replace(" ", "_"): v["median"] for c, v in conds.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(save_dir, "physiology_r2.csv"), index=False)
    print(df.to_string(index=False))

    # spread over seeds, at each (K, lambda) that has several
    summary = [{"latent": lat, "n_kernels": int(k), "lambda": float(lam), "n_seeds": int(len(g)),
                "mean": float(g.real.mean()), "min": float(g.real.min()), "max": float(g.real.max()),
                "highest_null": float(g[["local_null", "global_null", "circular_null"]].to_numpy().max())}
               for (lat, k, lam), g in df.groupby(["latent", "n_kernels", "lambda"]) if len(g) > 1]
    with open(os.path.join(save_dir, "physiology_r2.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (lat, g) in zip(axs, df.groupby("latent", sort=False)):
        x = np.arange(len(g))
        ax.errorbar(x, g.real, yerr=[g.real - g.q25, g.q75 - g.real], fmt="o", capsize=2, label="real (IQR over folds)")
        ax.plot(x, g.circular_null, "k_", markersize=12, label="circular null")
        ax.set_xticks(x)
        ax.set_xticklabels(g["name"], rotation=90)
        format_axis(ax, title=lat, ylabel=r"Test $R^2$ from spikes")
    axs[0].legend(frameon=False)
    fig.savefig(os.path.join(save_dir, "physiology_r2.svg"), transparent=True, bbox_inches="tight")
    plt.close(fig)


def run(audio_dir, seg_dir, save_dir, data_dir="", n_runs=10, split_by="timepoint", device="cuda", **train_kwargs):
    """`train`, `compare` and, if `data_dir` (the budgie audio + spikes folder) is given, `physiology`"""
    train_models(audio_dir, seg_dir, save_dir, device=device, **train_kwargs)
    compare(save_dir, device=device)
    if data_dir:
        physiology(data_dir, save_dir, n_runs=n_runs, split_by=split_by, device=device)


if __name__ == "__main__":
    fire.Fire({"run": run, "train": train_models, "compare": compare, "physiology": physiology})

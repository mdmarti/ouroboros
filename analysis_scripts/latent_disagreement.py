"""
Why do omega and gamma differ between models that fit the audio equally well? (Follow-up to plan item A5.)

    python -m analysis_scripts.latent_disagreement --save-dir SAVE         # [--device cpu]

SAVE is the folder of `robustness_experiments.py run`: its trained models are used as they are (nothing is trained), on the same
hold-out audio. Results go to SAVE/disagreement/.

The model is  -tau^2 y'' = omega^2 y + gamma (tau y') + g,  where g is the nonlinearity.

Possible reasons, and what they would look like
-----------------------------------------------
    quiet frames   omega and gamma mean little where there is no sound. Agreement is then good in loud frames
                   (agreement.csv: frames = loud; by_level.csv)
    trade-off      several combinations of the three terms give the same sound. Over a few cycles, y^3 acts like omega^2 y, and
                   omega^2 that fluctuates within a cycle acts like gamma. `total` then agrees between models, while the
                   parts do not, and the parts' differences cancel (compensation.csv)
    fit            the models describe the sound itself differently: `total` disagrees as well

Measures, on frames of `window_ms`
----------------------------------
    omega, gamma   the latents, averaged over the frame (as in `compare`, but without overlap between frames)
    *_used         what the omega^2 y term (or the gamma term) does: each term is projected on y and tau y' within the frame.
                   omega_used is the square root of its coefficient on y; gamma_used is the gamma term's coefficient on tau y'.
                   Unlike a plain average, moments where y is near 0, and omega has no effect, do not count
    *_total        the same for all three terms together, i.e. the frequency and damping of the model's sound. Models that fit
                   well must agree on this, so high agreement here is NOT evidence that the latents are identified: it is the
                   reference for the others
    *_data         the same for the true second derivative. No model is involved
The coefficients of the three terms add up exactly to those of the total. So the difference between two models in the omega
term is exactly made up of the difference in total, minus those in the other two terms; compensation.csv gives the share of each
(they sum to 1, and can be negative or above 1).

Three seeds give three pairs that share models: read the pairs one by one; there is no test.
"""

import json
import os
from itertools import combinations

import fire
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from analysis_scripts.common import format_axis, plt
from analysis_scripts.robustness_experiments import _agreement, _differs_only_in
from train.train import load_model
from utils import deriv_approx_d2y, deriv_approx_dy

TERMS = ("omega", "gamma", "nonlinearity")
NAMES = {"omega": "omega term", "gamma": "gamma term", "nonlinearity": "nonlinearity", "total": "fit (total)"}
COLORS = {"omega": "#2a78d6", "gamma": "#1baf7a", "nonlinearity": "#eda100", "total": "#a3a29c"}


def _project(term, y, v, n):
    """
    least squares coefficients of `term` on y and v (= tau y') within each frame of n samples. Arrays are chunks x time;
    returns chunks x frames, twice
    """
    k = y.shape[1] // n
    term, y, v = (x[:, : k * n].reshape(len(x), k, n) for x in (term, y, v))
    yy, vv, yv = (y * y).sum(2), (v * v).sum(2), (y * v).sum(2)
    ty, tv = (term * y).sum(2), (term * v).sum(2)
    det = yy * vv - yv**2
    with np.errstate(divide="ignore", invalid="ignore"):  # silent frames: nan
        return (ty * vv - tv * yv) / det, (tv * yy - ty * yv) / det


def _root(x):
    return np.sign(x) * np.sqrt(np.abs(x))


def frame_measures(terms, latents, y, v, n):
    """
    terms: omega^2 y, gamma v and g of one model; latents: omega and gamma. All chunks x time.
    -> dict of chunks x frames, incl. the coefficients on y ('y_<term>') and on v ('v_<term>')
    """
    k = y.shape[1] // n
    out = {name: x[:, : k * n].reshape(len(x), k, n).mean(2) for name, x in latents.items()}
    for name in TERMS:
        out[f"y_{name}"], out[f"v_{name}"] = _project(terms[name], y, v, n)
    for c in "yv":
        out[f"{c}_total"] = sum(out[f"{c}_{name}"] for name in TERMS)
    out["omega_used"], out["omega_total"] = _root(out["y_omega"]), _root(out["y_total"])
    out["gamma_used"], out["gamma_total"] = out["v_gamma"], out["v_total"]
    return out


def compensation(a, b, frames, part):
    """
    shares of the mean squared difference between models a and b in `part` ('omega': on y, 'gamma': on v) that are due to
    a different total, and that are cancelled by each of the other terms. Offsets between models count as differences
    """
    c = {"omega": "y", "gamma": "v"}[part]
    diff = {k: (a[f"{c}_{k}"] - b[f"{c}_{k}"])[frames] for k in TERMS + ("total",)}
    size = np.mean(diff[part] ** 2) or np.nan  # nan: the models are identical in this term
    others = {k: -np.mean(diff[part] * diff[k]) / size for k in TERMS if k != part}
    return {"total": np.mean(diff[part] * diff["total"]) / size, **others}


def _pooled(a, b):
    """r and concordance over all frames together"""
    r = _agreement([a], [b])
    return r[0] if len(r) else np.full(2, np.nan)


def _run_model(path, y, v_per_sample, dt, n, batch_size, device):
    """`frame_measures`, and shares of the model's second derivative; the latents are not smoothed, as in training"""
    model, *_ = load_model(path, device=device)
    model.eval()
    v = v_per_sample * model.tau / dt
    parts = []
    for i in range(0, len(y), batch_size):
        x, dx = (torch.from_numpy(z[i : i + batch_size, :, None]).to(model.device, torch.float32) for z in (y, v_per_sample))
        with torch.no_grad():
            # max_len_t: never switch to step by step processing, chunks are short
            omega, gamma, g, *_ = model.get_funcs(x, dx, dt, smoothing=False, max_len_t=1e6)
        omega, gamma, g = (z[..., 0].double().cpu().numpy() for z in (omega, gamma, g))
        yi, vi = y[i : i + batch_size], v[i : i + batch_size]
        terms = {"omega": omega**2 * yi, "gamma": gamma * vi, "nonlinearity": g}
        m = frame_measures(terms, {"omega": omega, "gamma": gamma}, yi, vi, n)
        k = yi.shape[1] // n
        for name, x in {**terms, "total": sum(terms.values())}.items():
            m[f"power_{name}"] = (x[:, : k * n].reshape(len(x), k, n) ** 2).mean(2)
        parts.append(m)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, model.tau


def analyze(y, models, data, manifest, n, loud_db):
    """tables from the frame measures of all models (`models`: name -> dict) and of the audio itself (`data`)"""
    k = y.shape[1] // n
    power = (y[:, : k * n].reshape(len(y), k, n) ** 2).mean(2)
    level = 10 * np.log10(np.maximum(power, 1e-30) / np.maximum(power.max(1, keepdims=True), 1e-30))
    fine = np.all([np.isfinite(m[f"{c}_total"]) for m in models.values() for c in "yv"], axis=0)
    fine &= np.isfinite(data["omega_data"]) & np.isfinite(data["gamma_data"]) & (power > 0)
    loud = fine & (level > -loud_db)

    agreement, by_level, shares = [], [], []
    edges = np.arange(0, 61, 10)
    for a, b in combinations(manifest, 2):
        kind = _differs_only_in(a, b)
        if kind is None:
            continue
        A, B = models[a["name"]], models[b["name"]]
        pair = {"kind": kind, "model_a": a["name"], "model_b": b["name"]}
        for latent in ("omega", "gamma"):
            for what in (latent, latent + "_used", latent + "_total"):
                for frames, use in (("all", fine), ("loud", loud)):
                    chunks = [i for i in range(len(use)) if use[i].sum() >= 5]
                    each = _agreement([A[what][i][use[i]] for i in chunks], [B[what][i][use[i]] for i in chunks])
                    r, ccc = _pooled(A[what][use], B[what][use])
                    agreement.append({**pair, "measure": what, "frames": frames, "r_within_chunk": np.median(each[:, 0]) if len(each) else np.nan,
                                      "r_pooled": r, "ccc_pooled": ccc, "n_frames": int(use.sum()), "n_chunks": len(each)})
                for lo, hi in zip(edges[:-1], edges[1:]):
                    use = fine & (level <= -lo) & (level > -hi)
                    if use.sum() >= 50:
                        by_level.append({**pair, "measure": what, "db_below_loudest": f"{lo}-{hi}", "mid_db": -(lo + hi) / 2,
                                         "r_pooled": _pooled(A[what][use], B[what][use])[0], "n_frames": int(use.sum())})
            for by, value in compensation(A, B, loud, latent).items():
                shares.append({**pair, "latent": latent, "due_to": by, "share": value})

    per_model = []
    for m in manifest:
        M = models[m["name"]]
        row = {key: m[key] for key in ("name", "seed", "n_kernels", "lambda")}
        total = M["power_total"][loud].sum()
        row["nonlinearity_power"] = M["power_nonlinearity"][loud].sum() / total
        for latent, c in (("omega", "y"), ("gamma", "v")):
            row[f"{latent}_vs_data_r"] = _pooled(M[latent][loud], data[latent + "_data"][loud])[0]
            row[f"{latent}_vs_data_ccc"] = _pooled(M[latent][loud], data[latent + "_data"][loud])[1]
            row[f"{latent}_total_vs_data_r"] = _pooled(M[latent + "_total"][loud], data[latent + "_data"][loud])[0]
            for t in TERMS:  # rms coefficient relative to that of the total
                row[f"{latent}_job_by_{t}"] = np.sqrt(np.mean(M[f"{c}_{t}"][loud] ** 2) / np.mean(M[f"{c}_total"][loud] ** 2))
        per_model.append(row)
    return pd.DataFrame(agreement), pd.DataFrame(by_level), pd.DataFrame(shares), pd.DataFrame(per_model), float(loud.sum() / fine.sum())


def _short(pair):
    a, b = pair.model_a, pair.model_b
    same = {"seed": lambda n: n.rsplit("seed", 1)[1], "n_kernels": lambda n: n.split("_")[0][1:],
            "lambda": lambda n: f"{float(n.split('_lam')[1].split('_')[0]):.3g}"}[pair.kind]
    return f"{same(a)} vs {same(b)}"


@plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
def _plot(agreement, by_level, shares, path):
    """seed pairs only. Rows: omega, gamma. Agreement of each measure, agreement by loudness, and what the differences are due to"""
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained")
    styles = {"": "-", "_used": "--", "_total": ":"}
    label = {"": "latent", "_used": "its term", "_total": "all terms"}
    for row, latent in zip(axs, ("omega", "gamma")):
        color, symbol = COLORS[latent], rf"$\{latent}$"
        t = agreement[(agreement.kind == "seed") & (agreement.frames == "loud")]
        base = agreement[(agreement.kind == "seed") & (agreement.frames == "all") & (agreement.measure == latent)]
        values = [base] + [t[t.measure == latent + s] for s in styles]
        for i, v in enumerate(values):
            row[0].plot(np.full(len(v), i) + np.linspace(-0.1, 0.1, len(v)), v.r_pooled, "o", color=color if i else COLORS["total"], ms=7, mec="white")
        row[0].set_xticks(range(4), ["latent,\nall frames", "latent,\nloud", "its term,\nloud", "all terms,\nloud"])
        row[0].set_xlim(-0.5, 3.5)
        format_axis(row[0], title=f"{symbol}: agreement between seeds", ylabel="r (each dot: two seeds)")
        for s, style in styles.items():
            g = by_level[(by_level.kind == "seed") & (by_level.measure == latent + s)].groupby("mid_db").r_pooled.median()
            row[1].plot(g.index, g, style, color=color, marker="o", ms=4, lw=2, label=label[s])
        row[1].legend(frameon=False, fontsize=8)
        format_axis(row[1], title=f"{symbol}: by loudness", xlabel="Level (dB re. loudest frame)", ylabel="Median r of seed pairs")
        for ax in row[:2]:
            ax.axhline(0, color="#a3a29c", lw=0.8, ls=":")
            ax.set_ylim(min(-0.1, ax.get_ylim()[0]), 1.05)
        c = shares[(shares.kind == "seed") & (shares.latent == latent)]
        pairs = list(c.groupby(["model_a", "model_b"], sort=False))
        by = [k for k in ("total", "nonlinearity", "omega", "gamma") if k != latent]
        for i, k in enumerate(by):
            v = [g[g.due_to == k].share.item() for _, g in pairs]
            row[2].bar(np.arange(len(v)) + (i - 1) * 0.27, v, 0.25, color=COLORS[k], label=NAMES[k])
        row[2].set_xticks(range(len(pairs)), [_short(g.iloc[0]) for _, g in pairs])
        row[2].axhline(0, color="#52514e", lw=0.8)
        low, high = row[2].get_ylim()
        row[2].set_ylim(low, high + 0.3 * (high - low))
        row[2].legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
        format_axis(row[2], title=f"{symbol} term: differences made up by", xlabel="Seeds", ylabel="Share of the difference")
    fig.savefig(path, transparent=True, bbox_inches="tight")
    plt.close(fig)


def run(save_dir, window_ms=5.0, loud_db=25.0, batch_size=16, device="cuda"):
    """
    save_dir: folder with manifest.json, holdout.npy and the models
    window_ms: should cover at least a few cycles of the sound
    loud_db: frames less than this far below the loudest frame of their chunk are "loud"
    """
    manifest = json.load(open(os.path.join(save_dir, "manifest.json")))
    holdout = np.load(os.path.join(save_dir, "holdout.npy")).astype(float)
    y = holdout.reshape(len(holdout), -1)
    dt = manifest[0]["dt"]
    n = int(round(window_ms / 1000 / dt))
    dy, d2y = deriv_approx_dy(y[..., None])[..., 0], deriv_approx_d2y(y[..., None])[..., 0]
    models, taus = {}, set()
    for m in tqdm(manifest, desc="models"):
        models[m["name"]], tau = _run_model(os.path.join(save_dir, m["name"]), y, dy, dt, n, batch_size, device)
        taus.add(float(tau))
        torch.cuda.empty_cache()
    assert len(taus) == 1, f"models have different tau, so omega and gamma have different units: {taus}"
    a, b = _project(-d2y * (tau / dt) ** 2, y, dy * tau / dt, n)
    tables = analyze(y, models, {"omega_data": _root(a), "gamma_data": b}, manifest, n, loud_db)
    agreement, by_level, shares, per_model, loud_share = tables

    out_dir = os.path.join(save_dir, "disagreement")
    os.makedirs(out_dir, exist_ok=True)
    for name, t in zip(("agreement", "by_level", "compensation", "per_model"), tables):
        t.to_csv(os.path.join(out_dir, name + ".csv"), index=False)
    with open(os.path.join(out_dir, "settings.json"), "w") as f:
        json.dump({"window_ms": window_ms, "loud_db": loud_db, "loud_share": loud_share}, f, indent=2)
    if (agreement.kind == "seed").any():
        _plot(agreement, by_level, shares, os.path.join(out_dir, "disagreement.svg"))

    print(f"\n{100 * loud_share:.0f}% of frames are loud. Median over pairs of models:\n\nAgreement (pooled r)")
    print(agreement.pivot_table(index=["kind", "measure"], columns="frames", values="r_pooled", aggfunc="median").round(2).to_string())
    print("\nDifferences between models in the omega and gamma terms are made up by (loud frames; rows sum to about 1)")
    print(shares.pivot_table(index=["kind", "latent"], columns="due_to", values="share", aggfunc="median").round(2).to_string())
    print("\nEach model (loud frames)")
    print(per_model.drop(columns=["seed", "n_kernels", "lambda"]).set_index("name").T.round(2).to_string())


if __name__ == "__main__":
    fire.Fire(run)

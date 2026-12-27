"""
What do omega, gamma and the nonlinearity's weights measure? Each is predicted, frame by frame, from properties measured
directly from the sound, without the model. Needs no labels, only several recordings.

    pitch      log frequency of the spectrogram's ridge (cubic), its slope, and the size of the slope
    amplitude  log amplitude (cubic), its rate of change, and the size of the change
    shape      log spectral flatness (tonal to noisy, cubic) and its rate of change

Predictions
-----------
A sound that follows the model's oscillator without its nonlinearity, tau^2 x'' = -omega^2 x - gamma tau x', has frequency
omega / (2 pi tau), and an amplitude A with d(log A)/dt = -gamma / (2 tau). So
    - omega should be explained by pitch, and equal it in Hz
    - gamma should be explained by amplitude (its rate of change) rather than by pitch, and equal -2 tau d(log A)/dt
There is no such prediction for the weights: the nonlinearity takes up what the two do not.

Method
------
    - linear regression, fit on all recordings but one and scored (R^2) on that one, for each recording in turn
    - every recording's mean is removed from predictors and latents first, so differences between recordings, for whatever
      reason, can neither help nor hurt. R^2 is about changes within a recording
    - `alone`: R^2 from one property. `unique`: how much R^2 drops when that property is left out of all three. Properties
      covary (louder frames are more tonal, say), so what they share is in no `unique`
    - null: latents shifted circularly within each call, by a random lag. This keeps their smoothness, and what depends on the
      call as a whole, and breaks only the frame by frame alignment. p is for `alone` (one-sided)
    - only voiced frames are used. For the weights, R^2 is the mean over weights, each scaled to unit variance

An unexplained part is not evidence of extra information in itself: it can also be noise.
"""

import json
import os

import numpy as np
import pandas as pd

from analysis_scripts.common import format_axis, plt

PROPERTIES = ("pitch", "amplitude", "shape")
LATENTS = ("omega", "gamma", "weights")
MIN_LAG = 10  # frames; well above the 4 ms that one frame averages over
RIDGE = 1e-4


def _properties(traj):
    """the predictors of one call (frames x columns, for each property), and d(log A)/dt in 1/s"""
    pitch, level = np.log(traj["pitch"]), 0.5 * np.log(traj["power"] + 1e-20)
    flat = traj["flatness"]
    d_pitch, d_level = np.gradient(pitch), np.gradient(level)
    return {"pitch": np.stack([pitch, d_pitch, np.abs(d_pitch)], 1),
            "amplitude": np.stack([level, d_level, np.abs(d_level)], 1),
            "shape": np.stack([flat, np.gradient(flat)], 1)}, d_level / 0.001


def _center(x, session):
    """removes each session's mean"""
    n = np.bincount(session)
    means = np.stack([np.bincount(session, c) / n for c in x.T], 1)
    return x - means[session]


def _scale(x, session):
    x = _center(x, session)
    return x / (x.std(0) + 1e-12)


def _design(raw, session):
    """columns ready for regression: extremes clipped, powers of the first column added, centered per session"""
    raw = np.clip(raw, *np.percentile(raw, [0.1, 99.9], axis=0))
    z = _scale(raw, session)
    first = z[:, :1]
    return _scale(np.hstack([z, first**2, first**3]), session)


class _HeldOut:
    """R^2 on each session of regressions fit to the others, for one set of predictors and any number of targets"""

    def __init__(self, A, session):
        self.rows = [np.flatnonzero(session == s) for s in range(session.max() + 1)]
        self.A = [A[r] for r in self.rows]
        gram = [a.T @ a / len(a) for a in self.A]  # sessions count equally
        eye = RIDGE * len(gram) * np.eye(A.shape[1])
        self.inverse = [np.linalg.inv(sum(g for j, g in enumerate(gram) if j != s) + eye) for s in range(len(gram))]

    def r2(self, Y):
        """sessions x targets"""
        Y = [Y[r] for r in self.rows]
        cross = [a.T @ y / len(y) for a, y in zip(self.A, Y)]
        out = []
        for s, (a, y) in enumerate(zip(self.A, Y)):
            beta = self.inverse[s] @ sum(c for j, c in enumerate(cross) if j != s)
            out.append(1 - ((y - a @ beta) ** 2).sum(0) / ((y**2).sum(0) + 1e-20))
        return np.stack(out)


def _shifted_rows(call, rng):
    """row order in which the frames of every call are rolled by a random lag"""
    order = np.arange(len(call))
    for rows in np.split(order.copy(), np.flatnonzero(np.diff(call)) + 1):
        n = len(rows)
        lag = rng.integers(MIN_LAG, n - MIN_LAG + 1) if n > 2 * MIN_LAG else n // 2
        order[rows] = np.roll(rows, lag)
    return order


def _identity(latent, predicted, session):
    """how close `latent` is to being equal to `predicted`: over all frames, session means removed"""
    x, y = _center(predicted[:, None], session)[:, 0], _center(latent[:, None], session)[:, 0]
    return {"corr": float(np.corrcoef(x, y)[0, 1]), "slope_of_latent_on_prediction": float(x @ y / (x @ x)),
            "corr_per_recording": [float(np.corrcoef(x[session == s], y[session == s])[0, 1]) for s in range(session.max() + 1)]}


def explain_latents(trajs, sessions, out_dir, n_shifts=200, seed=0, min_frames=24):
    """
    trajs: what `group_decoding.embed_calls` saved for each call; sessions: the recording of each call
    Writes explained.csv (each latent by each property, and by all), explained_per_recording.csv, weights.csv (each weight
    separately), summary.json (with the tests of the two predictions) and figures to `out_dir`
    """
    os.makedirs(out_dir, exist_ok=True)
    assert all("flatness" in t for t in trajs), "frames/ was made by an older version: delete it and rerun `embed`"
    use = [i for i, t in enumerate(trajs) if t["voiced"].sum() >= min_frames]
    names, session_of_call = np.unique(np.asarray(sessions)[use], return_inverse=True)
    assert len(names) >= 2, "need at least 2 recordings"
    raw, d_level, latents, n_frames = {p: [] for p in PROPERTIES}, [], {k: [] for k in LATENTS}, []
    for i in use:
        t, v = trajs[i], trajs[i]["voiced"]
        props, slope = _properties(t)  # rates of change before dropping silent frames, so that they do not span gaps
        for p in PROPERTIES:
            raw[p].append(props[p][v])
        d_level.append(slope[v])
        latents["omega"].append(np.log(np.maximum(t["omega"][v], 1.0))[:, None])
        latents["gamma"].append(t["gamma"][v][:, None])
        latents["weights"].append(t["weights"][v])
        n_frames.append(v.sum())
    call = np.repeat(np.arange(len(use)), n_frames)
    session = session_of_call[call]
    raw = {p: np.concatenate(x) for p, x in raw.items()}
    latents = {k: np.concatenate(x).astype(np.float64) for k, x in latents.items()}
    d_level, log_pitch = np.concatenate(d_level), raw["pitch"][:, 0].copy()
    tau = trajs[use[0]]["tau"]
    identities = {"omega = pitch (log Hz)": _identity(latents["omega"][:, 0], log_pitch, session),
                  "gamma = -2 tau d(log A)/dt": _identity(latents["gamma"][:, 0], -2 * tau * d_level, session)}

    varies = latents["weights"].std(0) > 1e-9 * (np.abs(latents["weights"]).max() + 1e-12)  # three weights are always 0
    weight_ids = np.flatnonzero(varies)
    latents["weights"] = latents["weights"][:, varies]
    columns = np.concatenate([[k] * latents[k].shape[1] for k in LATENTS])
    Y = _scale(np.hstack([latents[k] for k in LATENTS]), session)
    blocks = {p: _design(raw[p], session) for p in PROPERTIES}

    def by_latent(r2):  # sessions x targets -> sessions x latents
        return np.stack([r2[:, columns == k].mean(1) if (columns == k).any() else np.full(len(r2), np.nan) for k in LATENTS], 1)

    models = {p: _HeldOut(blocks[p], session) for p in PROPERTIES}
    models["all"] = _HeldOut(np.hstack(list(blocks.values())), session)
    per_target = {m: h.r2(Y) for m, h in models.items()}
    alone = {m: by_latent(r) for m, r in per_target.items()}
    without = {p: by_latent(_HeldOut(np.hstack([blocks[q] for q in PROPERTIES if q != p]), session).r2(Y)) for p in PROPERTIES}

    rng = np.random.default_rng(seed)
    null = {m: [] for m in models}
    for _ in range(n_shifts):
        shifted = Y[_shifted_rows(call, rng)]
        for m, h in models.items():
            null[m].append(by_latent(h.r2(shifted)).mean(0))
    null = {m: np.array(x) for m, x in null.items()}

    rows, per_recording = [], []
    for k, latent in enumerate(LATENTS):
        for m in models:
            r = alone[m][:, k]
            row = {"latent": latent, "property": m, "alone": r.mean(), "alone_min": r.min(), "alone_max": r.max(),
                   "null_mean": null[m][:, k].mean(), "null_95": np.percentile(null[m][:, k], 95),
                   "p": (1 + np.sum(null[m][:, k] >= r.mean())) / (1 + n_shifts)}
            if m != "all":
                gain = alone["all"][:, k] - without[m][:, k]
                row |= {"unique": gain.mean(), "unique_min": gain.min(), "unique_max": gain.max()}
            rows.append(row)
            per_recording += [{"latent": latent, "property": m, "recording": n, "alone": v} for n, v in zip(names, r)]
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "explained.csv"), index=False)
    pd.DataFrame(per_recording).to_csv(os.path.join(out_dir, "explained_per_recording.csv"), index=False)
    side = int(round(np.sqrt(len(varies))))
    pd.DataFrame({"y_power": weight_ids // side, "dy_power": weight_ids % side,
                  **{m: per_target[m][:, columns == "weights"].mean(0) for m in models}}
                 ).to_csv(os.path.join(out_dir, "weights.csv"), index=False)

    omega, gamma = LATENTS.index("omega"), LATENTS.index("gamma")
    differences = {"omega: pitch minus amplitude": alone["pitch"][:, omega] - alone["amplitude"][:, omega],
                   "gamma: amplitude minus pitch": alone["amplitude"][:, gamma] - alone["pitch"][:, gamma]}
    summary = {"n_recordings": len(names), "n_calls": len(use), "n_calls_too_short": len(trajs) - len(use),
               "n_frames": len(Y), "n_shifts": n_shifts, "identities": identities,
               "predictions": {k: {"mean_r2_difference": float(d.mean()), "per_recording": [float(v) for v in d],
                                   "recordings_as_predicted": f"{int((d > 0).sum())} of {len(d)}"} for k, d in differences.items()}}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(table.round(3).to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("identities", "predictions")}, indent=2))

    # ---- figures
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for k, (ax, latent) in enumerate(zip(axs, LATENTS)):
        t = table[table.latent == latent]
        x = np.arange(len(t))
        ax.bar(x - 0.2, t.alone, 0.4, color="tab:blue", label="alone")
        ax.bar(x + 0.2, t.unique.fillna(0), 0.4, color="tab:orange", label="unique")
        for i, m in enumerate(models):
            ax.plot(np.full(len(names), i - 0.2), alone[m][:, k], "k.", ms=4, label="recordings" if i == 0 else None)
        ax.plot(x - 0.2, t.null_95, "r_", ms=14, label="95th percentile, shifted")
        ax.set_xticks(x, t.property)
        format_axis(ax, title=latent if latent == "weights" else rf"$\{latent}$", ylabel=r"Held-out $R^2$" if k == 0 else "")
    axs[0].set_ylim(min(0, max(-0.5, table.alone_min.min())), 1)
    axs[-1].legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(out_dir, "explained.svg"), transparent=True, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, x, y, labels in (
        (axs[0], np.exp(log_pitch) / 1000, np.exp(latents["omega"][:, 0]) / 1000, ("Pitch (kHz)", r"$\omega / 2\pi\tau$ (kHz)")),
        (axs[1], *(_center(v[:, None], session)[:, 0] for v in (-2 * tau * d_level, latents["gamma"][:, 0])),
         (r"$-2\tau\, d(\log A)/dt$", r"$\gamma$ (recording means removed)"))):
        lims = [np.percentile(v, [0.5, 99.5]) for v in (x, y)]
        h = ax.hist2d(x, y, bins=100, range=[(a, b + 1e-12) for a, b in lims], cmin=1)
        line = [max(lims[0][0], lims[1][0]), min(lims[0][1], lims[1][1])]
        ax.plot(line, line, "k--", lw=1)
        fig.colorbar(h[3], ax=ax, label="frames")
        format_axis(ax, xlabel=labels[0], ylabel=labels[1])
        ax.locator_params(nbins=5)
    fig.savefig(os.path.join(out_dir, "predictions.svg"), transparent=True, bbox_inches="tight")
    plt.close(fig)

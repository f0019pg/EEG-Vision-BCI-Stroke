"""Online validation of EEG-triggered assistance from stored controller predictions.

Usage:
    python online_validation.py <folder with *_rehab_data.npz> [participant labels ...]

File names are <participant label>_<session>_rehab_data.npz.

Each *_rehab_data.npz holds the class predictions saved by the real-time controller:
pred_grasps / pred_releases (cued phases; 1 = grasp, 2 = release, 3 = rest),
pred_rests_g / pred_rests_r (rest phase, both decoders), is_timeout_list, and -1 as
the trial separator. Outputs: printed summary and Figure5_online_validation.png.
"""
import glob
import itertools
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

K = 5            # target-class predictions needed to complete assistance
N = 15           # decoder outputs compared between attempts and late rest
BIN = 0.5        # s, bins for the rest-phase time course (rest phase lasts 6 s)
REST_S = 6.0
ATT, REST = "#1f5fa8", "#7d7d7d"


def trials(a):
    a = np.asarray(a)
    idx = np.where(a == -1)[0]
    return [a[s + 1:(idx[i + 1] if i + 1 < len(idx) else len(a))].astype(int) for i, s in enumerate(idx)]


def signflip(d):
    d = np.asarray(d, float)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float(np.mean(np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12))


def cumulative(seqs):
    out = np.zeros(N + 1)
    for s in seqs:
        hit = np.where(np.cumsum(s[:N]) >= K)[0]
        if len(hit):
            out[hit[0] + 1:] += 1
    return 100 * out / len(seqs)


def session(path):
    z = np.load(path, allow_pickle=True)
    to = z["is_timeout_list"].astype(int)
    res = {}
    for task, ak, rk, lab, par in [("grasp", "pred_grasps", "pred_rests_g", 1, 0),
                                   ("release", "pred_releases", "pred_rests_r", 2, 1)]:
        A = [(t == lab).astype(int) for t in trials(z[ak]) if len(t) >= 3]
        R = [(t == lab).astype(int) for t in trials(z[rk]) if len(t) >= 6]
        RN = [r for r in R if len(r) >= 2 * N]      # rest phases long enough for the matched comparison
        if len(A) < 5 or len(RN) < 5:
            continue
        nb = int(REST_S / BIN)
        prof = np.full((len(R), nb), np.nan)
        for i, r in enumerate(R):
            b = np.clip((((np.arange(len(r)) + 0.5) * REST_S / len(r)) // BIN).astype(int), 0, nb - 1)
            for j in range(nb):
                if np.any(b == j):
                    prof[i, j] = r[b == j].mean()
        rec = 100 * np.mean(np.concatenate(A))
        res[task] = dict(
            rec=rec,
            spec_all=100 * (1 - np.mean(np.concatenate(R))),
            spec_late=100 * (1 - np.mean(np.concatenate([r[len(r) // 2:] for r in R]))),
            crit_any=100 * np.mean([np.cumsum(a).max() >= K for a in A]),
            completed=100 * (1 - to[par::2].mean()) if len(to) == 2 * len(A) else np.nan,
            ca=cumulative(A), cr=cumulative([r[-N:] for r in RN]),
            prof=100 * np.nanmean(prof, 0), n_trials=len(A))
    return res


def main():
    folder = sys.argv[1]
    ids = sys.argv[2:] or None
    data = {}
    for f in sorted(glob.glob(os.path.join(folder, "*_rehab_data.npz"))):
        pid = os.path.basename(f).split("_")[0]
        if ids and pid not in ids:
            continue
        for task, d in session(f).items():
            data.setdefault(task, {}).setdefault(pid, []).append(d)
    pids = sorted(data["grasp"], key=lambda p: (int(re.sub(r"\D", "", p) or 0), p))
    P = lambda task, key: np.array([np.nanmean([s[key] for s in data[task][p]], axis=0) for p in pids])
    print(f"participants {len(pids)}, sessions {sum(len(v) for v in data['grasp'].values())}")

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 4.4), gridspec_kw=dict(
        wspace=0.62, hspace=0.30, width_ratios=[1.15, 1.15, 0.8], left=0.13, right=0.985, top=0.95, bottom=0.11))
    sem = lambda a: np.std(a, axis=0, ddof=1) / np.sqrt(len(a))
    tg = (np.arange(int(REST_S / BIN)) + 0.5) * BIN
    x = np.arange(N + 1)
    for r, task in enumerate(["grasp", "release"]):
        rec, sa, sl = P(task, "rec"), P(task, "spec_all"), P(task, "spec_late")
        ca, cr, prof = P(task, "ca"), P(task, "cr"), P(task, "prof")
        ba, bl = (rec + sa) / 2, (rec + sl) / 2
        f = lambda v: f"{v.mean():.1f} +/- {v.std(ddof=1):.1f}"
        print(f"[{task}] trials {sum(s['n_trials'] for p in pids for s in data[task][p])} | recall {f(rec)} | "
              f"balanced whole rest {f(ba)} (p={signflip(ba - 50):.3f}), late rest {f(bl)} | "
              f"criterion in {N} outputs: attempts {f(ca[:, -1])} vs late rest {f(cr[:, -1])} "
              f"(p={signflip(ca[:, -1] - cr[:, -1]):.3f}) | glove completed {f(P(task, 'completed'))}")
        ax = axs[r, 0]
        m, e = prof.mean(0), sem(prof)
        ax.axvspan(3, 6, color="#e9eef5", lw=0, zorder=0)
        ax.fill_between(tg, m - e, m + e, color=REST, alpha=0.25, lw=0)
        ax.plot(tg, m, color=REST, marker="o", ms=3, lw=1.4)
        ax.axhline(rec.mean(), color=ATT, ls="--", lw=1.1)
        ax.text(5.9, rec.mean() + 3, "during attempts", color=ATT, fontsize=8, va="bottom", ha="right")
        ax.text(4.5, 5, "late rest", color="#51627a", fontsize=8, ha="center", va="bottom")
        ax.set(xlim=(0, 6), ylim=(0, 100), xticks=[0, 2, 4, 6], yticks=[0, 25, 50, 75, 100],
               ylabel=f"Windows classified\nas {task} (%)")
        ax = axs[r, 1]
        for c, col in [(ca, ATT), (cr, REST)]:
            m, e = c.mean(0), sem(c)
            ax.fill_between(x, m - e, m + e, color=col, alpha=0.22, lw=0)
            ax.plot(x, m, color=col, lw=1.6)
        ax.text(14.8, ca.mean(0)[-1] - 11, "attempts", color=ATT, fontsize=8, va="top", ha="right")
        ax.text(14.8, max(cr.mean(0)[-1] - sem(cr)[-1] - 5, 2), "late rest", color=REST, fontsize=8, va="top", ha="right")
        ax.set(xlim=(0, N), ylim=(0, 100), xticks=[0, 5, 10, 15], yticks=[0, 25, 50, 75, 100],
               ylabel="Trials reaching\ncriterion (%)")
        ax = axs[r, 2]
        a3, r3 = ca[:, -1], cr[:, -1]
        for i in range(len(a3)):
            ax.plot([0, 1], [a3[i], r3[i]], color="#b9b9b9", lw=0.9, zorder=1)
        ax.scatter(np.zeros(len(a3)), a3, s=16, color=ATT, zorder=2)
        ax.scatter(np.ones(len(r3)), r3, s=16, color=REST, zorder=2)
        ax.set(xlim=(-0.5, 1.5), ylim=(0, 104), xticks=[0, 1], yticks=[0, 25, 50, 75, 100],
               ylabel=f"Criterion within\n{N} outputs (%)")
        ax.set_xticklabels(["attempts", "late\nrest"])
        ax.text(0.5, 2, f"n = {len(pids)}, P = {signflip(a3 - r3):.3f}", fontsize=8, ha="center", va="bottom", color="#444444")
        for c in range(3):
            axs[r, c].text(-0.36 if c < 2 else -0.62, 1.03, "abcdef"[r * 3 + c], transform=axs[r, c].transAxes,
                           fontsize=10, fontweight="bold", va="bottom")
        pos = axs[r, 0].get_position()
        fig.text(0.012, pos.y0 + pos.height / 2, task.capitalize(), rotation=90, va="center", ha="center", fontweight="bold")
    axs[1, 0].set_xlabel("Time after rest cue (s)")
    axs[1, 1].set_xlabel("Decoder outputs since onset")
    fig.savefig("Figure5_online_validation.png")
    print("saved Figure5_online_validation.png")


if __name__ == "__main__":
    main()

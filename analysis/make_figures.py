"""
Build every figure used in the final report and website.

    python analysis/make_figures.py

Reads:
    models/episodes.jsonl            per-episode training stats (written by src/train.py)
    ppo_l4d2_tensorboard/<run>/      PPO diagnostics (optional; skipped if missing)
    eval/episodes.jsonl, traces.jsonl  evaluation results (optional; written by src/evaluate.py)
Writes PNGs to analysis/figures/.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import director_logic as dl  # noqa: E402

OUT = ROOT / "analysis" / "figures"

# One fixed colour per entity, used in every figure (validated categorical slots 1-3).
# Light theme is for the report and website; dark theme (the same hues stepped for a dark
# surface) is for the presentation slides. Dark files get a "_dark" suffix.
THEMES = {
    "light": dict(colors={"rl": "#2a78d6", "vanilla": "#eb6834", "random": "#1baf7a"},
                  ink="#0b0b0b", ink2="#52514e", muted="#8a8984", grid="#e4e3df", surface="#fcfcfb", band="#ecebe7"),
    "dark": dict(colors={"rl": "#3987e5", "vanilla": "#d95926", "random": "#199e70"},
                 ink="#f0efec", ink2="#c3c2b7", muted="#8f8d85", grid="#3a3936", surface="#1f1f1f", band="#302f2c"),
}
COLORS = dict(THEMES["light"]["colors"])
LABELS = {"rl": "RL Director", "vanilla": "Stock Director", "random": "Random policy"}
ORDER = ("vanilla", "rl", "random")
INK = INK2 = MUTED = GRID = SURFACE = BAND = None
SUFFIX = ""


def set_theme(name):
    global INK, INK2, MUTED, GRID, SURFACE, BAND, SUFFIX
    t = THEMES[name]
    COLORS.update(t["colors"])
    INK, INK2, MUTED, GRID, SURFACE, BAND = t["ink"], t["ink2"], t["muted"], t["grid"], t["surface"], t["band"]
    SUFFIX = "" if name == "light" else f"_{name}"
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "Calibri", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
        "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "legend.frameon": False, "legend.labelcolor": INK2, "lines.linewidth": 2,
    })


set_theme("light")


def load_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def rolling(v, w):
    v = np.asarray(v, float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        lo = max(0, i - w + 1)
        if i - lo + 1 >= max(3, w // 3):
            out[i] = v[lo:i + 1].mean()
    return out


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    name = name.replace(".png", f"{SUFFIX}.png")
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


def final_run(rows):
    """Episodes of the last training run (timestep restarts at the beginning of each fresh run)."""
    start = 0
    for i in range(1, len(rows)):
        if rows[i]["timestep"] < rows[i - 1]["timestep"]:
            start = i
    return rows[start:]


# ------------------------------------------------------------------ training
def fig_training(rows, window):
    ts = np.array([r["timestep"] for r in rows]) / 1000

    fig, ax = plt.subplots(figsize=(6.5, 3))
    ret = [r["return"] for r in rows]
    ax.scatter(ts, ret, s=8, color=COLORS["rl"], alpha=0.25, linewidths=0, label="Single episode")
    ax.plot(ts, rolling(ret, window), color=COLORS["rl"], label=f"{window}-episode average")
    ax.set_title("Episode return during training")
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Return per episode")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    save(fig, "training_return.png")

    fig, ax = plt.subplots(figsize=(6.5, 3))
    series = (("in_band_frac", "In target range", COLORS["rl"]),
              ("under_frac", "Too calm", MUTED),
              ("over_frac", "Too intense", INK))
    for key, label, color in series:
        y = rolling([r[key] for r in rows], window) * 100
        ax.plot(ts, y, color=color, label=label)
        last = y[~np.isnan(y)][-1]
        ax.text(ts[-1] + 0.4, last, f"{label} {last:.0f}%", color=INK2, va="center", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xlim(right=ts[-1] * 1.0)
    ax.set_title(f"Share of each episode by intensity zone ({window}-episode average)")
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("% of decision steps")
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    save(fig, "training_intensity_zones.png")

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for key, label, color in (("events_horde", "Hordes", COLORS["rl"]),
                              ("events_witch", "Witches", MUTED),
                              ("events_tank", "Tanks", INK)):
        y = rolling([r.get(key, 0) for r in rows], window)
        ax.plot(ts, y, color=color, label=label)
    total = {k: sum(r.get(k, 0) for r in rows) for k in ("events_horde", "events_witch", "events_tank")}
    ax.text(ts[len(ts) // 2], 1.0, f"Witches: {total['events_witch']} total, Tanks: {total['events_tank']} total "
            f"(across all {len(rows)} episodes)", color=INK2, ha="center", fontsize=9)
    ax.set_title(f"Events the agent spawned per episode ({window}-episode average)")
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Events per episode")
    ax.set_ylim(-0.3, 15)
    ax.legend(loc="center right", fontsize=9)
    save(fig, "training_events.png")


def fig_ppo_diagnostics(tb_dir):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("  tensorboard not installed; skipping PPO diagnostics")
        return
    ea = EventAccumulator(str(tb_dir))
    ea.Reload()
    panels = (("train/explained_variance", "Value function explained variance"),
              ("train/entropy_loss", "Policy entropy"),
              ("train/approx_kl", "Approximate KL per update"))
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6))
    for ax, (tag, title) in zip(axes, panels):
        vals = ea.Scalars(tag)
        x = np.array([v.step for v in vals]) / 1000
        y = np.array([v.value for v in vals])
        if tag == "train/entropy_loss":
            y = -y  # SB3 logs the negative entropy
        ax.plot(x, y, color=COLORS["rl"])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Steps (thousands)")
    fig.tight_layout()
    save(fig, "ppo_diagnostics.png")


def fig_reward():
    x = np.linspace(0, 1, 401)
    y = np.array([dl.band_reward(v) for v in x])
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.axvspan(dl.TARGET_LOW, dl.TARGET_HIGH, color=BAND, zorder=0)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.plot(x, y, color=COLORS["rl"])
    ax.text((dl.TARGET_LOW + dl.TARGET_HIGH) / 2, 1.12, "Target range", ha="center", color=INK2, fontsize=9)
    ax.text(dl.TARGET_LOW / 2, -0.9, "Too calm", color=INK2, fontsize=9, ha="center")
    ax.text((dl.TARGET_HIGH + 1) / 2, 0.6, "Too intense", color=INK2, fontsize=9, ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.15, 1.3)
    ax.set_xticks([0, dl.TARGET_LOW, dl.TARGET_HIGH, 1.0])
    ax.set_title("Per-step reward as a function of intensity")
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Reward per step")
    save(fig, "reward_function.png")


# ------------------------------------------------------------------ evaluation
def mean_ci(v, rng):
    v = np.asarray(v, float)
    if len(v) < 2:
        return v.mean(), 0.0, 0.0
    b = rng.choice(v, size=(4000, len(v)), replace=True).mean(axis=1)
    m = v.mean()
    return m, m - np.percentile(b, 2.5), np.percentile(b, 97.5) - m


def bar_panel(ax, by, key, title, rng, scale=1.0, fmt="{:.0f}"):
    conds = [c for c in ORDER if by.get(c)]
    xs = np.arange(len(conds))
    for x, c in zip(xs, conds):
        m, lo, hi = mean_ci([r.get(key, 0) or 0 for r in by[c]], rng)
        ax.bar(x, m * scale, width=0.62, color=COLORS[c], edgecolor=SURFACE, linewidth=2)
        ax.errorbar(x, m * scale, yerr=[[lo * scale], [hi * scale]], color=INK, capsize=3, linewidth=1)
        ax.text(x, (m + hi) * scale, " " + fmt.format(m * scale), ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(xs, [LABELS[c].replace(" ", "\n", 1) for c in conds], fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)


def fig_eval(rows, traces):
    rng = np.random.default_rng(0)
    rows = [r for r in rows if not r.get("error")]
    by = {c: [r for r in rows if r["condition"] == c] for c in ORDER}
    if not rows:
        print("  no evaluation results yet; skipping evaluation figures")
        return

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    bar_panel(axes[0], by, "in_band_frac", "In target range (% of run)", rng, 100)
    bar_panel(axes[1], by, "under_frac", "Too calm (% of run)", rng, 100)
    bar_panel(axes[2], by, "over_frac", "Too intense (% of run)", rng, 100)
    fig.tight_layout()
    save(fig, "eval_intensity_zones.png")

    fig, axes = plt.subplots(1, 4, figsize=(10, 3))
    bar_panel(axes[0], by, "damage", "Team damage per run", rng)
    bar_panel(axes[1], by, "incaps", "Incaps per run", rng, fmt="{:.2f}")
    bar_panel(axes[2], by, "deaths", "Deaths per run", rng, fmt="{:.2f}")
    bar_panel(axes[3], by, "game_seconds", "Run length (game s)", rng)
    fig.tight_layout()
    save(fig, "eval_outcomes.png")

    # One representative episode per condition: the one closest to its condition's median in-band share.
    picks = {}
    for c in ORDER:
        tr = [t for t in traces if t["condition"] == c]
        eps = {r["episode"]: r for r in by.get(c, [])}
        if not tr or not eps:
            continue
        med = np.median([r["in_band_frac"] for r in eps.values()])
        picks[c] = min((t for t in tr if t["episode"] in eps),
                       key=lambda t: abs(eps[t["episode"]]["in_band_frac"] - med))
    if picks:
        fig, axes = plt.subplots(len(picks), 1, figsize=(6.5, 1.7 * len(picks)), sharex=True)
        axes = np.atleast_1d(axes)
        for ax, (c, t) in zip(axes, picks.items()):
            x = [p["t"] for p in t["trace"]]
            y = [p["intensity"] for p in t["trace"]]
            ax.axhspan(dl.TARGET_LOW, dl.TARGET_HIGH, color=BAND, zorder=0)
            ax.plot(x, y, color=COLORS[c])
            ax.set_ylim(0, 1)
            ax.set_yticks([0, dl.TARGET_LOW, dl.TARGET_HIGH, 1])
            ax.set_title(LABELS[c], fontsize=10)
        axes[-1].set_xlabel("Game seconds")
        fig.supylabel("Intensity", color=INK2, fontsize=10)
        fig.tight_layout()
        save(fig, "eval_intensity_traces.png")

    fig_policy_by_zone(traces)


def fig_policy_by_zone(traces):
    """What the trained policy chooses, grouped by the intensity just before the decision."""
    zones = (("Too calm", lambda i: i < dl.TARGET_LOW),
             ("In range", lambda i: dl.TARGET_LOW <= i <= dl.TARGET_HIGH),
             ("Too intense", lambda i: i > dl.TARGET_HIGH))
    acts = {z: [] for z, _ in zones}
    for t in traces:
        if t["condition"] != "rl":
            continue
        tt = t["trace"]
        for prev, cur in zip(tt, tt[1:]):
            for z, test in zones:
                if test(prev["intensity"]):
                    acts[z].append(cur["action"])
    if not any(acts.values()):
        return
    panels = (
        ("Chose the highest special infected level (%)", lambda a: 100 * np.mean([x[0] == 4 for x in a]), "{:.0f}%"),
        ("Mean common infected level (0 to 3)", lambda a: np.mean([x[1] for x in a]), "{:.1f}"),
        ("Chose a horde, Witch or Tank (%)", lambda a: 100 * np.mean([x[2] > 0 for x in a]), "{:.0f}%"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9))
    names = [z for z, _ in zones]
    for ax, (title, fn, fmt) in zip(axes, panels):
        vals = [fn(acts[z]) if acts[z] else 0 for z in names]
        ax.bar(range(3), vals, width=0.62, color=COLORS["rl"], edgecolor=SURFACE, linewidth=2)
        for x, v in enumerate(vals):
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=9)
        ax.set_xticks(range(3), names, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(vals) * 1.18 if max(vals) else 1)
    fig.supxlabel("Intensity just before the decision", color=INK2, fontsize=9.5)
    fig.tight_layout()
    save(fig, "eval_policy_by_zone.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=25, help="rolling-average window in episodes")
    ap.add_argument("--tb-run", default="MaskablePPO_5", help="TensorBoard run folder of the final training run")
    ap.add_argument("--themes", default="light,dark", help="comma-separated: light (report/web), dark (slides)")
    args = ap.parse_args()

    rows = final_run(load_jsonl(ROOT / "models" / "episodes.jsonl"))
    tb = ROOT / "ppo_l4d2_tensorboard" / args.tb_run
    ev, tr = load_jsonl(ROOT / "eval" / "episodes.jsonl"), load_jsonl(ROOT / "eval" / "traces.jsonl")
    for theme in args.themes.split(","):
        set_theme(theme.strip())
        print(f"[{theme}] Training figures:")
        if rows:
            print(f"  final run: {len(rows)} episodes, {rows[-1]['timestep']} steps")
            fig_training(rows, args.window)
        if tb.is_dir():
            fig_ppo_diagnostics(tb)
        fig_reward()
        print(f"[{theme}] Evaluation figures:")
        fig_eval(ev, tr)


if __name__ == "__main__":
    main()

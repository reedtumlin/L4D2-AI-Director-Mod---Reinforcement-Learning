"""
Evaluate the trained RL Director against the stock (vanilla) L4D2 Director and a random policy.

    python src/evaluate.py                         # 30 episodes per condition at 8x
    python src/evaluate.py --episodes 50 --conditions vanilla,rl
    python src/evaluate.py --summarize             # only print the summary of existing results

Conditions:
    vanilla  the stock Director, untouched (no overrides, no events)
    rl       the trained MaskablePPO policy, deterministic (its best guess each step)
    random   picks uniformly among the legal actions each step (same masking/budget as rl)

Conditions are run round-robin (vanilla, rl, random, vanilla, ...) so any drift over a long run
(server state, machine load) affects all of them equally. Every finished episode is appended to
eval/episodes.jsonl straight away, and a re-run resumes where it stopped. Episodes cut short by a
server error are logged with "error" and don't count toward the target.

Per-step traces (intensity, infected counts, actions) go to eval/traces.jsonl for plotting.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import director_logic as dl
from test_pipeline import L4D2DirectorEnv, TIMESCALE

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "ppo_director_latest.zip"
DEFAULT_OUT = ROOT / "eval"
CONDITIONS = ("vanilla", "rl", "random")
MAX_FAILURES = 5  # consecutive failed resets before giving up

# Metrics shown in the summary table (all per episode).
SUMMARY_KEYS = (
    "in_band_frac", "under_frac", "over_frac", "mean_intensity", "intensity_std",
    "damage", "incaps", "deaths", "completed", "wiped", "game_seconds",
    "mean_si", "mean_common", "tank_frac", "tank_seen",
    "events_horde", "events_witch", "events_tank",
)


def random_legal_action(mask, rng):
    """Uniform choice among the legal options of each sub-action (mask is flat over ACTION_NVEC)."""
    action, start = [], 0
    for n in dl.ACTION_NVEC:
        legal = np.flatnonzero(mask[start:start + n])
        action.append(int(rng.choice(legal)))
        start += n
    return np.array(action)


def load_rows(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_episode(env, condition, model, rng):
    """Play one episode. Returns (episode_row, trace)."""
    env.vanilla = condition == "vanilla"
    obs, _ = env.reset()
    trace = []
    info = {}
    while True:
        if condition == "rl":
            action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        elif condition == "random":
            action = random_legal_action(env.action_masks(), rng)
        else:
            action = np.zeros(len(dl.ACTION_NVEC), dtype=int)  # ignored in vanilla mode
        obs, reward, terminated, truncated, info = env.step(action)
        s = env.prev_state
        trace.append({
            "t": round(info.get("elapsed", 0.0), 1),
            "intensity": round(env.tracker.intensity, 4),
            "stress": round(env.tracker.last_stress, 4),
            "reward": round(float(reward), 4),
            "si": s["si_count"], "tank": s["tank_count"], "witch": s["witch_count"],
            "common": s["common_count"], "alive": info.get("alive"),
            "progress": round(float(info.get("progress", s["progress"])), 4),
            "action": [int(a) for a in action] if condition != "vanilla" else None,
            "event_fired": bool(info.get("event_fired", False)),
        })
        if terminated or truncated:
            break

    stats = info.get("episode_stats", env.tracker.summary())
    intens = np.array([p["intensity"] for p in trace]) if trace else np.zeros(1)
    row = {
        "condition": condition,
        "time": time.time(),
        "steps": len(trace),
        "return": float(sum(p["reward"] for p in trace)),
        "error": info.get("error"),
        **stats,
        "intensity_std": float(np.std(intens)),
        "peak_intensity": float(np.max(intens)),
        "mean_si": float(np.mean([p["si"] for p in trace])) if trace else 0.0,
        "mean_common": float(np.mean([p["common"] for p in trace])) if trace else 0.0,
        "tank_frac": float(np.mean([p["tank"] > 0 for p in trace])) if trace else 0.0,
        "tank_seen": int(any(p["tank"] > 0 for p in trace)),
        "witch_seen": int(any(p["witch"] > 0 for p in trace)),
    }
    if condition != "vanilla" and trace:
        row["si_level_counts"] = dict(Counter(p["action"][0] for p in trace))
        row["common_level_counts"] = dict(Counter(p["action"][1] for p in trace))
    return row, trace


def ci95(values, rng, n_boot=5000):
    """Mean and bootstrap 95% confidence interval."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0]), float(v[0])
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def perm_test(a, b, rng, n_perm=10000):
    """Two-sided permutation test p-value for a difference in means."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    observed = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if abs(pooled[:len(a)].mean() - pooled[len(a):].mean()) >= observed:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def summarize(out_dir):
    rows = [r for r in load_rows(out_dir / "episodes.jsonl") if not r.get("error")]
    if not rows:
        print("No finished evaluation episodes yet.")
        return
    rng = np.random.default_rng(0)
    by_cond = {c: [r for r in rows if r["condition"] == c] for c in CONDITIONS}
    present = [c for c in CONDITIONS if by_cond[c]]

    summary = {"episodes": {c: len(by_cond[c]) for c in present}, "metrics": {}, "p_values": {}}
    lines = [f"{'metric':<16}" + "".join(f"{c + f' (n={len(by_cond[c])})':>28}" for c in present)]
    for key in SUMMARY_KEYS:
        cells, summary["metrics"][key] = [], {}
        for c in present:
            vals = [float(r.get(key, 0) or 0) for r in by_cond[c]]
            m, lo, hi = ci95(vals, rng)
            summary["metrics"][key][c] = {"mean": m, "ci_low": lo, "ci_high": hi}
            cells.append(f"{m:>10.3f} [{lo:7.3f},{hi:7.3f}]")
        lines.append(f"{key:<16}" + "".join(f"{cell:>28}" for cell in cells))

    # RL vs each baseline on the main metrics
    if "rl" in present:
        for other in (c for c in present if c != "rl"):
            for key in ("in_band_frac", "under_frac", "over_frac", "mean_intensity", "damage", "incaps", "deaths"):
                a = [float(r.get(key, 0) or 0) for r in by_cond["rl"]]
                b = [float(r.get(key, 0) or 0) for r in by_cond[other]]
                summary["p_values"][f"rl_vs_{other}/{key}"] = perm_test(a, b, rng)

    print("\n".join(lines))
    if summary["p_values"]:
        print("\nPermutation-test p-values (difference in means):")
        for k, p in summary["p_values"].items():
            print(f"  {k:<32} p = {p:.4f}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out_dir / 'summary.json'} and summary.txt")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=30, help="finished episodes per condition")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--timescale", type=float, default=TIMESCALE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarize", action="store_true", help="only summarize existing results")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.out)
        return

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        sys.exit(f"Unknown condition(s): {', '.join(sorted(unknown))}")

    model = None
    if "rl" in conditions:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(args.model)
        print(f"[Eval] Loaded {args.model} ({model.num_timesteps} training steps)")

    ep_path, tr_path = args.out / "episodes.jsonl", args.out / "traces.jsonl"
    done = Counter(r["condition"] for r in load_rows(ep_path) if not r.get("error"))
    rng = np.random.default_rng(args.seed + sum(done.values()))
    print(f"[Eval] Target {args.episodes} per condition; already done: {dict(done) or 'none'}")

    env = L4D2DirectorEnv(verbose=False, timescale=args.timescale)
    t0 = time.monotonic()
    failures = 0
    try:
        while any(done[c] < args.episodes for c in conditions):
            for cond in conditions:
                if done[cond] >= args.episodes:
                    continue
                try:
                    row, trace = run_episode(env, cond, model, rng)
                    failures = 0
                except (RuntimeError, TimeoutError) as e:  # e.g. bots never left the saferoom
                    failures += 1
                    print(f"[Eval] {cond}: reset/episode failed ({e}); retrying ({failures}/{MAX_FAILURES}).")
                    if failures >= MAX_FAILURES:
                        raise
                    env.close()  # force a cold server boot on the next reset
                    env.server = None
                    continue
                row["episode"] = done[cond] + (0 if row.get("error") else 1)
                with ep_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                if row.get("error"):
                    print(f"[Eval] {cond}: episode hit a server error ({row['error']}); will redo it.")
                    continue
                with tr_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"condition": cond, "episode": row["episode"], "trace": trace}) + "\n")
                done[cond] += 1
                mins = (time.monotonic() - t0) / 60
                print(f"[Eval] {cond:<7} ep {done[cond]:>3}/{args.episodes} | in-band {row['in_band_frac']:.0%} "
                      f"mean I {row['mean_intensity']:.2f} | dmg {row['damage']:.0f} incaps {row['incaps']} "
                      f"deaths {row['deaths']} | {'completed' if row.get('completed') else 'wiped' if row.get('wiped') else 'time up'} "
                      f"| {mins:.0f} min elapsed", flush=True)
    except KeyboardInterrupt:
        print("\n[Eval] Interrupted; finished episodes are saved. Re-run to resume.")
    finally:
        env.close()
    summarize(args.out)


if __name__ == "__main__":
    main()

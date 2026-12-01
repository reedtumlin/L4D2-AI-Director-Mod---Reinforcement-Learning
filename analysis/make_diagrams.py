"""
Draw the design diagrams for the final report (architecture, one decision step, episode lifecycle).

    python analysis/make_diagrams.py

Blue boxes are code written for this project; gray boxes are the game or third-party add-ons.
Writes PNGs to analysis/figures/.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb"
OURS_FILL, OURS_EDGE = "#e3eefb", "#2a78d6"
THEIRS_FILL, THEIRS_EDGE = "#efeeea", "#8a8984"
GROUP_EDGE = "#c9c8c2"

plt.rcParams.update({"font.family": "Calibri", "font.size": 10,
                     "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub=None, ours=True, size=10):
    fill, edge = (OURS_FILL, OURS_EDGE) if ours else (THEIRS_FILL, THEIRS_EDGE)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=fill, edgecolor=edge, linewidth=1.4))
    if sub:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=size, weight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=size - 1.5, color=INK2,
                linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, weight="bold", color=INK)
    return (x, y, w, h)


def group(ax, x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="none", edgecolor=GROUP_EDGE, linewidth=1.2, linestyle=(0, (4, 3))))
    ax.text(x + 0.15, y + h - 0.12, label, ha="left", va="top", fontsize=10.5, weight="bold", color=INK2)


def arrow(ax, p, q, label=None, color=INK2, both=False, lx=0, ly=0.1, rad=0.0, ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=11,
                                 color=color, linewidth=1.2, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha=ha, va="bottom",
                fontsize=8.5, color=INK2, linespacing=1.15)


def legend(ax, x, y):
    for i, (ours, text) in enumerate(((True, "Written for this project"), (False, "Game / third-party"))):
        fill, edge = (OURS_FILL, OURS_EDGE) if ours else (THEIRS_FILL, THEIRS_EDGE)
        ax.add_patch(FancyBboxPatch((x + i * 2.3, y), 0.3, 0.2, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor=fill, edgecolor=edge, linewidth=1.2))
        ax.text(x + i * 2.3 + 0.4, y + 0.1, text, va="center", fontsize=9, color=INK2)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print(f"  wrote {name}")


# ------------------------------------------------------------------ 1. architecture
def architecture():
    fig, ax = canvas(11, 5.6)
    ax.text(0.3, 5.35, "System architecture", fontsize=13, weight="bold", color=INK, va="top")

    group(ax, 0.3, 0.75, 5.7, 4.2, "L4D2 dedicated server (srcds, 8x speed)")
    eng = box(ax, 0.55, 3.35, 5.2, 0.9, "Source engine + stock AI Director",
              "runs the map; spawns infected within the limits it is given", ours=False)
    rw, ry, rh = 1.2, 2.0, 0.95
    rx = [0.55 + i * (rw + 0.133) for i in range(4)]
    bots = box(ax, rx[0], ry, rw, rh, "Left 4 Bots 2", "survivor bot AI", ours=False, size=9.5)
    unl = box(ax, rx[1], ry, rw, rh, "Director\nUnlocker", None, ours=False, size=9.5)
    ax.text(rx[1] + rw / 2, ry + 0.14, "spawn-limit cvar", ha="center", fontsize=8.5, color=INK2)
    tools = box(ax, rx[2], ry, rw, rh, "rl_director_\ntools", None, size=9.5)
    ax.text(rx[2] + rw / 2, ry + 0.14, "spawns, saferoom", ha="center", fontsize=8.5, color=INK2)
    log = box(ax, rx[3], ry, rw, rh, "rl_state_\nlogger", None, size=9.5)
    ax.text(rx[3] + rw / 2, ry + 0.14, "state every 1 s", ha="center", fontsize=8.5, color=INK2)
    box(ax, 0.55, 1.0, 5.2, 0.7, "Metamod:Source + SourceMod + left4dhooks", ours=False, size=9.5)
    for b in (bots,):
        arrow(ax, (b[0] + rw / 2, ry + rh), (b[0] + rw / 2, eng[1]), color=MUTED, both=True)
    for b in (unl, tools):
        arrow(ax, (b[0] + rw / 2, ry + rh), (b[0] + rw / 2, eng[1]), color=MUTED)
    arrow(ax, (log[0] + rw / 2, eng[1]), (log[0] + rw / 2, ry + rh), color=MUTED)

    state = box(ax, 6.3, 2.1, 1.15, 0.75, "rl_state.json", "on disk", ours=False, size=9.5)

    group(ax, 7.75, 0.75, 3.0, 4.2, "Python (this repo)")
    env = box(ax, 8.0, 3.2, 2.5, 1.05, "L4D2DirectorEnv", "test_pipeline.py\nGymnasium env, server control")
    logic = box(ax, 8.0, 2.05, 2.5, 0.85, "director_logic.py", "intensity, reward, budget,\naction mask, observation", size=9.5)
    ppo = box(ax, 8.0, 1.0, 2.5, 0.8, "MaskablePPO policy", "train.py / evaluate.py / demo.py", size=9.5)

    arrow(ax, (log[0] + rw, ry + rh / 2), (state[0], state[1] + 0.375), "JSON", ly=0.03)
    arrow(ax, (state[0] + state[2], state[1] + 0.5), (env[0], env[1] + 0.25), "read", lx=-0.15, ly=0.0)
    arrow(ax, (env[0], env[1] + 0.8), (eng[0] + eng[2], eng[1] + 0.6),
          "RCON: spawn limits, events,\nmap reload, timescale", ly=0.04)
    arrow(ax, (env[0] + 1.25, env[1]), (logic[0] + 1.25, logic[1] + logic[3]), both=True)
    arrow(ax, (logic[0] + 1.25, logic[1]), (ppo[0] + 1.25, ppo[1] + ppo[3]), both=True)

    legend(ax, 0.3, 0.25)
    save(fig, "diagram_architecture.png")


# ------------------------------------------------------------------ 2. one decision step
def sequence():
    lanes = (("MaskablePPO\npolicy", True), ("L4D2DirectorEnv +\ndirector_logic", True),
             ("RCON /\nrl_director_tools", True), ("Game server +\nstock Director", False),
             ("rl_state_logger\n→ rl_state.json", True))
    W, H = 10, 7.4
    fig, ax = canvas(W, H)
    ax.text(0.3, H - 0.25, "One decision step (every 5 seconds of game time)", fontsize=13, weight="bold",
            color=INK, va="top")
    xs = [1.1 + i * 1.95 for i in range(len(lanes))]
    top = H - 0.85
    for x, (name, ours) in zip(xs, lanes):
        box(ax, x - 0.82, top - 0.7, 1.64, 0.7, name, ours=ours, size=9)
        ax.plot([x, x], [0.5, top - 0.7], color=GROUP_EDGE, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0)

    msgs = [
        (1, 0, "1. observation (22 values) + action mask"),
        (0, 1, "2. action [SI level, common level, event]"),
        (1, 1, "3. check budget and limits;\n    build the spawn-limit string"),
        (1, 2, "4. l4d2_directoroptions_overwrite \"MaxSpecials=…\""),
        (1, 2, "5. sm_rl_spawn tank|witch  /  director_force_panic_event"),
        (2, 3, "6. apply limits, spawn the event"),
        (3, 3, "7. Director and bots play on\n    (5 game-s = 0.6 s real time at 8x)"),
        (3, 4, "8. state written every game-second"),
        (4, 1, "9. env waits until t + 5 s, reads state"),
        (1, 1, "10. damage, incaps, deaths → stress → intensity;\n      reward; budget +1"),
        (1, 0, "11. reward + next observation (PPO stores the step)"),
    ]
    y = top - 1.15
    for a, b, text in msgs:
        if a == b:
            ax.add_patch(FancyArrowPatch((xs[a], y), (xs[a], y - 0.32), connectionstyle="arc3,rad=-1.4",
                                         arrowstyle="-|>", mutation_scale=10, color=INK2, linewidth=1.1))
            ax.text(xs[a] + 0.3, y - 0.16, text, fontsize=8.5, color=INK, va="center", linespacing=1.15)
            y -= 0.52
        else:
            ax.add_patch(FancyArrowPatch((xs[a], y), (xs[b], y), arrowstyle="-|>", mutation_scale=11,
                                         color=OURS_EDGE if a in (0, 1) and b in (0, 1) else INK2,
                                         linewidth=1.2, shrinkA=0, shrinkB=0))
            left = min(xs[a], xs[b])
            ax.text(left + 0.1, y + 0.05, text, fontsize=8.5, color=INK, va="bottom")
            y -= 0.43
    legend(ax, 5.3, H - 0.42)
    save(fig, "diagram_decision_step.png")


# ------------------------------------------------------------------ 3. episode lifecycle
def lifecycle():
    W, H = 10, 4.6
    fig, ax = canvas(W, H)
    ax.text(0.3, H - 0.25, "Episode lifecycle during training and evaluation", fontsize=13, weight="bold",
            color=INK, va="top")
    bw, bh, y1, y2 = 1.75, 0.95, 2.6, 0.75
    row1 = [
        ("Boot server", "first episode or\nafter a crash (~25 s)", False),
        ("Add 4 bots", "sb_add until\n4 survivors exist", True),
        ("Leave saferoom", "sm_rl_leave_saferoom\nstarts the Director", True),
        ("Speed up", "host_timescale 8", True),
        ("Decision loop", "one action every\n5 game-seconds", True),
    ]
    xs = [0.3 + i * 1.95 for i in range(len(row1))]
    for x, (t, s, ours) in zip(xs, row1):
        box(ax, x, y1, bw, bh, t, s, ours=ours, size=10)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + bw, y1 + bh / 2), (b, y1 + bh / 2))

    ends = [("Map completed", "bots reach the end\nsaferoom"), ("Team wiped", "all survivors down"),
            ("Time up", "1,000 game-s\n(truncated)")]
    ex = [5.95, 7.85, 9.75 - bw]
    ex = [4.05, 5.95 + 0.0, 7.85]
    for x, (t, s) in zip(ex, ends):
        box(ax, x, y2, bw, bh, t, s, ours=False, size=10)
        arrow(ax, (xs[4] + bw / 2, y1), (x + bw / 2, y2 + bh), color=MUTED)
    reset = box(ax, 0.3, y2, 2.9, bh, "Warm reset (~9 s)", "host_timescale 1, then `map c2m1_highway`\non the running server", size=10)
    arrow(ax, (ex[0], y2 + bh / 2), (reset[0] + reset[2], y2 + bh / 2), "after any\noutcome", ly=0.05)
    arrow(ax, (xs[1] + bw / 2 - 0.3, y2 + bh), (xs[1] + bw / 2 - 0.3, y1), color=OURS_EDGE)
    ax.text(xs[1] + bw / 2 - 0.2, (y2 + bh + y1) / 2, "next episode", fontsize=8.5, color=INK2, va="center")
    ax.text(9.7, 0.3, "A server crash or RCON failure ends the episode early and the next reset reboots srcds.",
            fontsize=8.5, color=INK2, ha="right")
    legend(ax, 0.3, 0.2 - 0.0)
    save(fig, "diagram_episode_lifecycle.png")


if __name__ == "__main__":
    architecture()
    sequence()
    lifecycle()

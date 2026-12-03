# RL Director for Left 4 Dead 2

**Project INDY-1, AI 7993 Capstone, Fall 2026, Reed Tumlin**

This project replaces the pacing decisions of Left 4 Dead 2's AI Director with a reinforcement learning agent. Every 5 seconds of game time the agent looks at the state of the survivors and the infected and decides how many special infected and common zombies the Director is allowed to spawn, and whether to send a horde, a Witch or a Tank. It is trained with MaskablePPO to keep the game's intensity inside a target range: challenging without overwhelming the survivors.

All training and testing happen in the real game, on a dedicated server running at 8x speed with four Left 4 Bots 2 survivor bots.

- Project website: https://docs.google.com/document/d/1AB58B9KojCFwUnmaHMy0G8yUR1eJXYe2qc_Tyj7MEVI/edit?tab=t.0
- Final report (PDF): linked from the website
- Presentation video: linked from the website

## How it works

```
 L4D2 dedicated server (srcds, 8x speed)                Python (this repo)
 ┌──────────────────────────────────────┐              ┌─────────────────────────────────┐
 │ Left 4 Bots 2 survivors play the map │              │ L4D2DirectorEnv (Gymnasium)     │
 │                                      │  state JSON  │   reads state, builds 22-value  │
 │ rl_state_logger.sp ── every 1 s ─────┼────────────► │   observation, computes reward  │
 │                                      │              │                                 │
 │ rl_director_tools.sp  (sm_rl_spawn,  │    RCON      │ MaskablePPO policy picks        │
 │   sm_rl_leave_saferoom, spectator)◄──┼──────────────┤   [SI level, common level,      │
 │ VScript Director Unlocker            │              │    event] every 5 game-seconds  │
 │   (l4d2_directoroptions_overwrite)   │              │                                 │
 └──────────────────────────────────────┘              └─────────────────────────────────┘
```

1. `rl_state_logger.sp` writes the game state (survivor health, incaps, ammo, map progress, live infected by type) to `rl_state.json` once per game-second.
2. `src/test_pipeline.py` (`L4D2DirectorEnv`) reads that file, turns it into a 22-value observation, and tracks an **intensity** value (0 to 1) that rises with damage, incaps, deaths and live infected and decays with a half-life of about 12 seconds.
3. The policy outputs an action from `MultiDiscrete([5, 4, 4])`:
   - **special infected level** 0-4 (max specials, per-class limit, respawn interval)
   - **common zombie level** 0-3 (common limit 5 / 15 / 30 / 50)
   - **event**: none, horde (costs 8), Witch (30) or Tank (40), paid from a budget that earns 1 point per decision, up to 60
4. The action is sent over RCON. The spawn limits go through the `l4d2_directoroptions_overwrite` cvar, and events through `sm_rl_spawn` / `director_force_panic_event`. Action masking blocks events the agent can't afford, a second Tank, or a third Witch.
5. Reward is +1 per step while intensity is inside 0.25-0.60, falling linearly to -0.5 at intensity 0 and -1 at intensity 1. Penalties: -1 per incap, -5 per death, -20 for a team wipe. Bonus for finishing the map: +10 plus 2.5 per living survivor.

All of the numbers that shape behavior (actions, costs, intensity, reward) are in `src/director_logic.py`.

## Repository layout

| Path | What it is |
|---|---|
| `src/director_logic.py` | Action decoding, event budget, action mask, intensity model, reward, observation (no server needed) |
| `src/test_pipeline.py` | `L4D2DirectorEnv`: server launch, warm map resets, headless episode start, RCON, state reading |
| `src/train.py` | MaskablePPO training with checkpoints, TensorBoard and a per-episode JSONL log |
| `src/evaluate.py` | Runs the trained model, the stock Director and a random policy on the same map and compares them |
| `src/demo.py` | Watchable demo at 1x: launches the game client as a spectator and announces Director decisions in chat |
| `src/check_status.py` | Lists loaded SourceMod plugins and extensions over RCON (debugging) |
| `tests/test_director_logic.py` | Unit tests for reward, intensity, budget, masking and observation |
| `analysis/make_figures.py` | Builds the report figures from training and evaluation logs into `analysis/figures/` |
| `sourcemod/scripting/` | Source for the two SourceMod plugins this project uses; `build.sh` compiles and installs them |
| `sourcemod/scripting/legacy/` | Earlier bot-spawning plugins from October, kept for the record (not used anymore) |
| `server/cfg/server.cfg` | The dedicated server config used for training |
| `models/` | `ppo_director_latest.zip` (final model, 40,448 steps) and `episodes.jsonl` (training log) |
| `eval/` | Evaluation results: per-episode stats, per-step traces, summary tables |
| `legacy/` | Early prototypes (VScript test, first startup and RCON scripts) from September and October |

## Reproducing the project

Tested on Windows 10 with Python 3.13. Everything runs on one machine.

### 1. Dedicated server

1. Install the **Left 4 Dead 2 Dedicated Server** with SteamCMD (app 222860) to `C:\l4d2_server`. A different location works if you change `SRCDS_DIR` in `src/test_pipeline.py` and `SM_DIR` in `sourcemod/build.sh`.
2. Install **Metamod:Source** and **SourceMod** into `C:\l4d2_server\left4dead2\addons`.
3. Install these server add-ons:
   - **Left 4 DHooks Direct** (`left4dhooks`): both plugins include it.
   - **VScript Director Unlocker** (`l4d2_unlock_director.smx`): provides the `l4d2_directoroptions_overwrite` cvar used to set spawn limits at runtime.
   - **Left 4 Bots 2** (Steam Workshop item 3022416274): the survivor bot AI. Copy its `.vpk` into `left4dead2\addons`.
4. Copy `server/cfg/server.cfg` to `C:\l4d2_server\left4dead2\cfg\server.cfg`. The RCON password in it must match `RCON_PASSWORD` in `src/test_pipeline.py`. The server only listens locally, but change the password if your machine is reachable from outside.
5. Compile and install the plugins (Git Bash):
   ```bash
   bash sourcemod/build.sh
   ```

### 2. Python environment

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python tests/test_director_logic.py     # should print "10 passed"
```

### 3. Train

```bash
python src/train.py --timesteps 40000 --quiet          # about 9 hours at 8x
python src/train.py --timesteps 20000 --resume         # continue from models/ppo_director_latest.zip
tensorboard --logdir ppo_l4d2_tensorboard
```

The environment boots the server itself, adds four bots, moves them out of the saferoom (which starts the Director and Left 4 Bots 2's auto-lead), and switches to 8x speed. Between episodes it reloads the map on the running server, which takes about 9 seconds. Checkpoints are saved every 2,048 steps to `models/`.

### 4. Evaluate

```bash
python src/evaluate.py --episodes 30        # RL vs stock Director vs random, about 2 hours
python src/evaluate.py --summarize          # print the summary table again
python analysis/make_figures.py             # rebuild all figures
```

### 5. Watch it play

```bash
python src/demo.py                          # trained Director at normal speed, game client spectates
python src/demo.py --vanilla                # stock Director for comparison
```

You need the normal L4D2 game installed for the spectator view. Accept the insecure-mode popup when the client launches.

## Things that broke and how they were fixed

| Problem | Fix |
|---|---|
| The state logger always reported 0 special infected | Count infected by `m_zombieClass` instead of by entity name |
| Starting a run needed a script clicking through the game client | `sm_rl_leave_saferoom` teleports the bots past the saferoom, which starts the Director with no client |
| srcds crashed when loading a map above 1x speed | Set `host_timescale 1` before every map load and switch to 8x once the round starts |
| `changelevel` to the same map crashed srcds | Use `map` for warm resets |
| Each reset took about 28 seconds | Keep the server running and reload the map instead of rebooting (about 9 seconds) |
| The prototype agent spammed Witches | Cap of two live Witches, enforced through action masking |

## Results

Final training run: 433 episodes, 40,448 steps on `c2m1_highway`, about 8 hours at 8x.

- Mean episode return rose from 91.8 (first 5k steps) to 96.3 (last 5k steps).
- Time spent in the target intensity range rose from 58% to 67%, mostly by cutting time spent "too calm".
- The value function's explained variance went from about 0 to 0.97.

Evaluation: 30 runs per condition on `c2m1_highway`, run in rotation, mean with 95% bootstrap confidence interval (`eval/summary.txt`).

| Metric (per run) | Stock Director | RL Director | Random policy |
|---|---|---|---|
| Time in target intensity range | 47% [43, 52] | **72% [70, 75]** | 55% [51, 59] |
| Time too calm | 50% | 20% | 41% |
| Time too intense | 2.7% | 8.0% | 3.8% |
| Team damage | 128 | 300 | 216 |
| Incaps / deaths | 0.47 / 0.03 | 0.67 / 0.23 | 0.47 / 0.13 |
| Map completed | 100% | 100% | 100% |

- RL vs stock and RL vs random on time in range: p < 0.001 (permutation test). Incaps and deaths were not significantly different from the stock Director.
- The policy raises pressure when the game is calm (highest special infected level 89% of the time) and backs off when it is too intense (14%). Its main weakness is calling hordes when intensity is already high.
- During training the sampled policy triggered about 12 hordes per episode, but so does the random policy. The deterministic policy uses about 5 hordes and 1 Witch per run and never chooses a Tank.

## Limitations

- Survivors are Left 4 Bots 2 bots, not people. No human playtests were run.
- Trained and evaluated on a single map (`c2m1_highway`).
- One machine, one server instance, so total training was limited to about 40k decisions.
- The reward makes Tanks a poor choice (expensive and risky), so the agent never learned to use them.

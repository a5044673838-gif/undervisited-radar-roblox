# undervisited-radar-roblox

[![u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/a5044673838-gif/undervisited-radar-roblox/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/a5044673838-gif/undervisited-radar-roblox/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty. `main.py` reads one snapshot of Roblox game records and ranks the
under-25,000-visit games most likely to pass 100,000 visits within the next
30 days.

## How it works

The snapshots in this competition are simulated, so the forecaster is fitted
on the kit's 12 public practice snapshots (2,325 eligible games, 68
breakouts) rather than on real Roblox data — in the simulation, names,
creators, ids and dates carry no signal. The model is a logistic regression
over 22 features of each game's 14-day history:

- **Recent level** — mean and median daily visits over the last 3 days.
- **Growth slope** — log-linear slope over 14 and 7 days, with +10
  smoothing so a single small nonzero day cannot explode the slope.
- **Shape, not just speed** — whether the climb is sustained (up-days,
  last day vs the 3-day max) or a one-day spike that fades (a spike day
  followed by decay is the classic false positive).
- **Staying power** — favorites share and average session length, which
  separate games that keep players from games that flash and fade.
- **Age and distance** — days since release and how far the game still is
  from 100,000 visits at its recent pace.
- **Relative features** — a game's slope minus the week's median slope over
  eligible games, and its log level minus the week's median log level.
  Platform drift differs by week type, so an absolute slope confounds the
  week's drift with the game's own momentum; measuring each game against
  its week's median isolates the game's own signal.

The **week type** is read off the platform's own drift (total daily visits
on the last day vs the first day across all games): a falling platform means
a week where nothing broke out, so the answer is the empty list; a flat
platform means a quiet week (3 picks); a rising one a normal week (6
picks); a surging one a viral week (10 picks).

On the 12 practice snapshots the program scores **76/100 dev points**
(leave-one-snapshot-out: 6.827/12 — viral weeks 0.45–0.86, normal weeks
0.27–0.54, one quiet week 0.70, and all three no-breakout weeks correctly
answered with an empty list). Quiet weeks remain the weak spot: some
breakouts there are indistinguishable from similar non-breakouts in the
simulation, which caps the achievable score.

## Run it

```sh
python3 main.py
```

The program reads `/input/<id>.in` and writes `{"ranked": [...]}` to
`/output/<id>.out` (at most 10 eligible game ids, likeliest first; an empty
list when the week looks like a no-breakout week). For local testing, point
it at other directories with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`, or
pass input and output paths directly:

```sh
MAKEFUN_INPUT_DIR=./in MAKEFUN_OUTPUT_DIR=./out python3 main.py
python3 main.py ./in/p01.in ./out/p01.out
```

Pure Python 3.13 standard library, deterministic (two runs produce
byte-identical output), no network, ~0.06 s per snapshot.

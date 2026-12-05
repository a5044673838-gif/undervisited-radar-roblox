"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from /input/<id>.in
and writes {"ranked": [...]} (at most 10 eligible game ids, likeliest first)
to /output/<id>.out. Pure Python 3.13 standard library, deterministic, no
network, no randomness.

How it works
------------
The hidden snapshots are simulated, so the forecaster is fitted on the kit's
12 public practice snapshots (2,325 eligible games, 68 breakouts) rather than
on real Roblox data: names, creators, ids and dates carry no signal in the
simulation. The model is a logistic regression over 24 features of each
game's 14-day history (recent level, log-linear growth slope with +10
smoothing so one-day spikes on tiny counts cannot explode it, sustained
climb vs single-spike shape, favorites share and session length as staying
power, age, and how far the game still is from 100k), plus three week-level
features. Two of the 24 are relative to the week itself, added in a revision
pass: a game's slope minus the week's median slope, and its log level minus
the week's median log level over eligible games. The platform drifts up in
viral weeks and down in quiet ones, so an absolute slope confounds the
week's drift with the game's own momentum; the relative features isolate
the game's own momentum, which is what has to carry it past 100k. The
week type is read off the platform's own drift (total daily visits on the
last day vs the first day across all games): a falling platform means a
week where nothing broke out, so the answer is the empty list; a flat
platform means a quiet week (3 picks); a rising one a normal week (6
picks); a surging one a viral week (10 picks). Picks are the eligible
games with the highest breakout probability, in that order.

Fitted on the 12 practice snapshots the model scores 6.83/12 in
leave-one-snapshot-out checks with the two relative features, against
6.74/12 without them under the same fitter (viral weeks 0.64-0.86, normal
weeks 0.26-0.54, one quiet week 0.70, and all three no-breakout weeks
correctly answered with an empty list). Quiet weeks stay the weak spot:
two of their three breakouts sit below the top 3, and one quiet week's
breakouts rank 9th and 114th, which no ranking of this form can reach.

List length is fixed per week type (0 / 3 / 6 / 10), not chosen from the
model's probabilities. An expected-score rule was tried and rejected in a
revision pass: choosing k to maximise the expected score under the model's
probabilities and an empirical per-band breakout count scored 6.450/12 in
leave-one-out checks against 6.742 for the fixed rule, because the fitted
probabilities are badly under-confident (the top pick of a quiet week is
given ~0.14 while the top three are right two times in three), so the rule
cut lists short exactly where an extra pick would have paid. The fixed
rule stays until a calibrated probability is available.
"""

import json
import math
import os
import statistics
import sys

# Logistic-regression weights fitted on the kit's 12 practice snapshots
# (2,325 eligible games, 68 breakouts; L2 = 1.0, 400 gradient steps).
# The two relative features (slope14_rel, log_last3_rel) are added in
# picks_for, after the week's median log level is known.
BIAS = -3.313673
WEIGHTS = {
    "log_last3": 0.223611,
    "log_med3": 0.00795,
    "slope14": 0.19318,
    "slope7": -0.015069,
    "proj10": 0.081538,
    "r3": -0.080393,
    "r7": -0.028459,
    "spike3": 0.06297,
    "min3_ratio": 0.074177,
    "last_over_max3": 0.170434,
    "med3_ratio": -0.163688,
    "up_days7": 0.188755,
    "cv3": 0.021288,
    "fav": 0.195258,
    "sess": 0.108524,
    "log_age": -0.130748,
    "need": 0.066825,
    "launch": 0.153505,
    "launch_decline": 0.046246,
    "wk_med_slope": 0.163693,
    "wk_frac_grow": 0.12885,
    "wk_plat_ratio": 0.11388,
    "slope14_rel": 0.175595,
    "log_last3_rel": 0.208711,
}
MEANS = {
    "log_last3": 4.712229,
    "log_med3": 4.568441,
    "slope14": 0.014242,
    "slope7": 0.013829,
    "proj10": 4.782966,
    "r3": 2.291393,
    "r7": 3.178414,
    "spike3": 1.281087,
    "min3_ratio": 0.75936,
    "last_over_max3": 0.841232,
    "med3_ratio": 2.165559,
    "up_days7": 2.607742,
    "cv3": 0.228367,
    "fav": 0.052467,
    "sess": 13.89871,
    "log_age": 3.572775,
    "need": 106.233601,
    "launch": 0.127312,
    "launch_decline": 0.052903,
    "wk_med_slope": 0.002155,
    "wk_frac_grow": 0.252903,
    "wk_plat_ratio": 1.433299,
    "slope14_rel": 0.012087,
    "log_last3_rel": -0.098662,
}
SDS = {
    "log_last3": 1.546112,
    "log_med3": 1.663157,
    "slope14": 0.094154,
    "slope7": 0.14363,
    "proj10": 1.992641,
    "r3": 3.301142,
    "r7": 3.586308,
    "spike3": 0.368406,
    "min3_ratio": 0.240608,
    "last_over_max3": 0.182947,
    "med3_ratio": 3.146056,
    "up_days7": 1.138242,
    "cv3": 0.270075,
    "fav": 0.029847,
    "sess": 7.748136,
    "log_age": 1.581743,
    "need": 207.724435,
    "launch": 0.333322,
    "launch_decline": 0.22384,
    "wk_med_slope": 0.012724,
    "wk_frac_grow": 0.092613,
    "wk_plat_ratio": 0.460345,
    "slope14_rel": 0.091722,
    "log_last3_rel": 1.548104,
}


def log_slope(vals, smooth=10.0):
    """Slope of log(visits + smooth) against day index, nonzero days only.

    The +10 smoothing keeps a single small nonzero day at the end of a
    mostly-zero history (a brand-new launch) from exploding the slope.
    """
    pts = [(i, math.log(v + smooth)) for i, v in enumerate(vals) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def week_stats(games):
    """Platform drift for the snapshot: median growth slope, share of games
    growing, and total daily visits on the last day vs the first day."""
    elig = [g for g in games if g["visits"] < 25000]
    slopes = [log_slope(g["daily_visits"]) for g in elig]
    firsts = [g["daily_visits"][0] for g in games if g["daily_visits"]]
    lasts = [g["daily_visits"][-1] for g in games if g["daily_visits"]]
    tot_first = sum(firsts)
    tot_last = sum(lasts)
    return {
        "med_slope": statistics.median(slopes) if slopes else 0.0,
        "frac_grow": (sum(1 for s in slopes if s > 0.05) / len(slopes)
                      if slopes else 0.0),
        "plat_ratio": (tot_last / tot_first) if tot_first > 0 else 1.0,
    }


def game_features(g, wk):
    """The 22 base features the fitted model reads for one game. The two
    relative features (slope14_rel, log_last3_rel) are added in picks_for,
    once the week's median log level is known."""
    dv = list(g["daily_visits"]) or [0]
    n = len(dv)
    w3 = min(3, n)
    w7 = min(7, n)
    last3 = _mean(dv[-w3:])
    prev3 = _mean(dv[-2 * w3:-w3]) if n >= 2 * w3 else last3
    last7 = _mean(dv[-w7:])
    first7 = _mean(dv[:w7])
    med3 = statistics.median(dv[-w3:])
    med_prev3 = (statistics.median(dv[-2 * w3:-w3])
                 if n >= 2 * w3 else med3)
    s7 = log_slope(dv[-w7:])
    s14 = log_slope(dv)
    up_days = sum(1 for i in range(max(1, n - 6), n) if dv[i] > dv[i - 1])
    return {
        "log_last3": math.log(last3 + 1),
        "log_med3": math.log(med3 + 1),
        "slope14": s14,
        "slope7": s7,
        "proj10": math.log(med3 + 1) + min(max(s7, -0.05), 0.2) * 10,
        "r3": last3 / prev3 if prev3 > 0 else (9.0 if last3 > 0 else 0.0),
        "r7": last7 / first7 if first7 > 0 else (9.0 if last7 > 0 else 0.0),
        "spike3": max(dv[-w3:]) / last3 if last3 > 0 else 0.0,
        "min3_ratio": min(dv[-w3:]) / last3 if last3 > 0 else 0.0,
        "last_over_max3": (dv[-1] / max(dv[-w3:])
                           if max(dv[-w3:]) > 0 else 0.0),
        "med3_ratio": (med3 / med_prev3
                       if med_prev3 > 0 else (9.0 if med3 > 0 else 0.0)),
        "up_days7": float(up_days),
        "cv3": (statistics.pstdev(dv[-w3:]) / last3) if last3 > 0 else 0.0,
        "fav": g["favorites"] / g["visits"] if g["visits"] else 0.0,
        "sess": float(g["avg_session_min"]),
        "log_age": math.log(g["days_since_release"]),
        "need": (((100000 - g["visits"]) / 30.0) / last3
                 if last3 > 0 else 99.0),
        "launch": 1.0 if g["days_since_release"] <= 4 else 0.0,
        "launch_decline": (1.0 if (g["days_since_release"] <= 4
                                   and n >= 2 and dv[-1] < dv[-2])
                           else 0.0),
        "wk_med_slope": wk["med_slope"],
        "wk_frac_grow": wk["frac_grow"],
        "wk_plat_ratio": wk["plat_ratio"],
    }


def breakout_prob(feats):
    z = BIAS
    for k, w in WEIGHTS.items():
        z += w * (feats[k] - MEANS[k]) / SDS[k]
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def picks_for(snapshot):
    """Rank the eligible games and return at most 10 ids, likeliest first."""
    games = snapshot["games"]
    wk = week_stats(games)
    ratio = wk["plat_ratio"]
    if ratio < 1.05:
        k = 0  # platform falling: a week where nothing broke out
    elif ratio < 1.30:
        k = 3  # quiet week: 2-4 breakouts, keep the list short
    elif ratio < 1.70:
        k = 6  # normal week: 4-8 breakouts
    else:
        k = 10  # viral week: 11-18 breakouts
    if k == 0:
        return []
    elig = [g for g in games if g["visits"] < 25000]
    feats = {g["id"]: game_features(g, wk) for g in elig}
    # The two relative features need the week's median log level first.
    med_log = (statistics.median([f["log_last3"] for f in feats.values()])
               if feats else 0.0)
    scored = []
    for g in elig:
        f = feats[g["id"]]
        f["slope14_rel"] = f["slope14"] - wk["med_slope"]
        f["log_last3_rel"] = f["log_last3"] - med_log
        scored.append((breakout_prob(f), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


def run_one(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = picks_for(snapshot)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")
    return picks


def main(argv):
    if len(argv) >= 3:
        run_one(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        sys.stderr.write("no .in file in %s\n" % in_dir)
        return 1
    for name in names:
        stem = name[:-3]
        run_one(os.path.join(in_dir, name),
                os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

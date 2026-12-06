#!/usr/bin/env python3
"""Undervisited Radar — rank the next breakout Roblox game.

Model: logistic regression on 15 engineered features of the 14-day
daily-visits series (level, trend, momentum, projection). Fit on the
challenge's public history; validated with leave-one-week-out (LOSO)
mean score 0.317. Empty weeks (no qualifying game) predicted 3/3.
Only Python 3.13 standard library is used.
"""

import json
import math
import os
import statistics
import sys

MEANS = [4.7122287438902815, 0.016293598712833913, 0.015594170312875971, 3.3335560315235275, 0.05246721000601697, 13.898709677419355, 3.6516849955654793, 8.06029058782559, 40.18051465987376, 2.0683870967741935, 12.341615081484285, 0.2768051584428772, 0.009724782343004997, 9.337784100810183, 1.5082971781099581]
STDS = [1.5461124279882392, 0.10113394735029563, 0.15212091515647652, 1.5789591251701605, 0.029846974926636682, 7.74813570720197, 1.4809064955449678, 1.3149902098839392, 196.1567485755326, 4.027759934096771, 102.25941628532219, 1.6739637749500746, 0.059876894273935666, 1.738823347453975, 14.97409976090171]
WEIGHTS = [0.48234100688546716, 0.5726811053215397, -0.3447780268326089, -0.40559054661555866, 0.42932983591311197, 0.11148073360476576, -0.6247913564488337, -0.27151314736082277, -0.10561767050269996, -0.4495810634785586, 0.26040570297099114, 0.0480099133983787, 0.05442908304749664, 0.6298409577122946, -0.2179656323796649]
BIAS = -4.74528891328683


def daily14(game):
    """14-day daily-visits series, zero-padded at the front."""
    daily = list(game.get("daily_visits") or [])
    daily = [float(v) for v in daily]
    if len(daily) < 14:
        daily = [0.0] * (14 - len(daily)) + daily
    return daily[-14:]


def slope_log(vals):
    """Linear-regression slope of log(v) vs index over v > 0; <2 points -> 0."""
    pts = [(i, math.log(v)) for i, v in enumerate(vals) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    num = sum((p[0] - mx) * (p[1] - my) for p in pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return num / den


def features(game):
    """15 engineered features for one game."""
    visits = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    sess = float(game.get("avg_session_min") or 0)
    age = float(game.get("days_since_release") or 0)
    daily = daily14(game)

    last3 = sum(daily[-3:]) / 3.0
    prev3 = sum(daily[-6:-3]) / 3.0
    sl = slope_log(daily)
    sl7 = slope_log(daily[-7:])
    fav_ratio = favorites / max(1.0, visits)
    req = max(((100000.0 - visits) / 30.0) / (last3 + 1.0), 0.01)
    momentum = (last3 + 1.0) / (prev3 + 1.0)
    zeros = float(sum(1 for v in daily if v == 0))
    spike = daily[-1] / (sum(daily[-4:-1]) / 3.0 + 1.0)

    # 30-day projection of daily visits, damped log-trend.
    s = max(-0.3, min(0.45, sl))
    stay = 0.5 + sess / 40.0 + fav_ratio
    decay = min(0.99, 0.92 + 0.05 * stay)
    proj = visits
    cur = last3
    for t in range(30):
        cur *= math.exp(s * decay ** t)
        proj += cur

    return [
        math.log1p(last3),
        sl,
        sl7,
        math.log(req),
        fav_ratio,
        sess,
        math.log1p(age),
        math.log1p(visits),
        momentum,
        zeros,
        spike,
        sl * sess,
        sl * fav_ratio * 10.0,
        math.log1p(proj),
        proj / 100000.0,
    ]


def week_stats(games):
    """Week-level drift/growth context for gating and thresholds."""
    est_num = 0.0
    est_den = 0.0
    ratios = []
    for game in games:
        visits = float(game.get("visits") or 0)
        daily = daily14(game)
        first4 = sum(daily[:4])
        last4 = sum(daily[-4:])
        if visits >= 25000:
            est_num += last4
            est_den += first4
        if first4 > 200:
            ratios.append(last4 / first4)
    est_drift = (est_num / est_den) if est_den > 0 else 1.0
    median_growth = statistics.median(ratios) if ratios else 1.0
    return est_drift, median_growth


def predict(feats):
    """Sigmoid of the standardized logistic model, z clamped to [-35, 35]."""
    z = BIAS
    for j in range(len(WEIGHTS)):
        z += WEIGHTS[j] * (feats[j] - MEANS[j]) / STDS[j]
    z = max(-35.0, min(35.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_games(games):
    """Ranked list of game ids predicted to cross 100k visits next."""
    est_drift, median_growth = week_stats(games)
    if est_drift < 0.90 and median_growth < 0.90:
        return []
    threshold = 0.05 if median_growth > 1.2 else 0.15
    if median_growth > 1.2:
        cap = 10
    elif median_growth > 1.0:
        cap = 6
    else:
        cap = 4
    scored = []
    for game in games:
        visits = float(game.get("visits") or 0)
        if visits >= 25000:
            continue
        prob = predict(features(game))
        if prob >= threshold:
            scored.append((game.get("id"), prob))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [gid for gid, _ in scored[:cap]]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    if not os.path.isdir(input_dir):
        input_dir = "input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if not os.path.isdir(output_dir):
        output_dir = "output"
    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError:
        pass

    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        # No readable input directory: nothing to rank, exit cleanly
        # instead of crashing the whole run.
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, name[:-3] + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        games = data.get("games") or []
        ranked = rank_games(games)
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump({"ranked": ranked}, fh)
        except OSError:
            continue


if __name__ == "__main__":
    main()

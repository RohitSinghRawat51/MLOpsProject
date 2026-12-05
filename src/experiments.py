import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from drift import calculate_psi
from gate import should_promote
from inject_drift import make_drifted_prod

TARGET = "Global_active_power"
FEATURES = [
    "hour", "day_of_week", "month", "is_weekend",
    "Global_active_power_lag_1h", "Global_active_power_lag_24h", "Global_active_power_lag_168h",
    "Global_active_power_roll_mean_24h", "Global_active_power_roll_std_24h",
]
WEEK = pd.Timedelta(days=7)
MIN_HOURS = 100                          # weeks with fewer hours (outages) are not scored
DRIFT_START = pd.Timestamp("2010-04-30")
WAIT_DAYS, WINDOW_DAYS, SHADOW_DAYS = 28, 180, 28
SCHEDULE_WEEKS = 8
MIN_GAIN = 0.05
POLICIES = ["none", "scheduled", "psi + gate", "error + gate", "error, no gate"]

read = lambda n: pd.read_csv(f"data/{n}.csv", index_col=0, parse_dates=True)
train, val, prod = read("train"), read("val"), read("prod")
month_ref = {m: train[train.index.month == m][TARGET].values for m in range(1, 13)}


def fit(df):
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    return model.fit(df[FEATURES], df[TARGET])


def abs_err(model, df):
    return (df[TARGET] - model.predict(df[FEATURES])).abs().values


def windows(df):
    """Non-overlapping 7-day windows: (start, end, frame)."""
    t = df.index.min().normalize()
    while t < df.index.max():
        yield t, t + WEEK, df.loc[t: t + WEEK - pd.Timedelta(hours=1)]
        t += WEEK


def signals(model, start, frame):
    y = frame[TARGET].values
    month = (start + WEEK / 2).month
    return {
        "rel_error": np.abs(y - model.predict(frame[FEATURES])).mean() / y.mean(),   # scale-free
        "psi": calculate_psi(month_ref[month], y),
        "month": month,
    }


base = fit(train)                         # the starting champion (trained on 2006-2008 only)


def calibrate():
    """Per-month thresholds = worst value seen in the drift-free 2009 year, for that
    month and its two neighbours (so each threshold rests on about 12 weeks, not 4)."""
    rows = [signals(base, s, f) for s, _, f in windows(val) if len(f) >= MIN_HOURS]
    cal = pd.DataFrame(rows)
    thr = {"rel_error": {}, "psi": {}}
    for m in range(1, 13):
        near = cal[cal["month"].isin([(m - 2) % 12 + 1, m, m % 12 + 1])]
        thr["rel_error"][m], thr["psi"][m] = near["rel_error"].max(), near["psi"].max()
    return thr


def simulate(stream, policy, thr):
    """Run one policy through the stream week by week and report how well it served."""
    history = pd.concat([train, val, stream])
    champion, last_retrain, pending = base, stream.index.min(), None
    served, retrains, promotions = [], 0, 0

    def recent_data(until):
        return history[(history.index < until) & (history.index >= until - pd.Timedelta(days=WINDOW_DAYS))]

    for start, end, frame in windows(stream):
        scored = len(frame) >= MIN_HOURS
        if scored:
            served.append((start, abs_err(champion, frame), frame[TARGET].values))

        # a retrain that was triggered earlier moves forward when its time comes
        if pending and pending["stage"] == "wait" and end >= pending["train_at"]:
            pending = {"stage": "shadow", "challenger": fit(recent_data(end)),
                       "shadow_start": end, "decide_at": end + pd.Timedelta(days=SHADOW_DAYS)}
            retrains += 1
        elif pending and pending["stage"] == "shadow" and end >= pending["decide_at"]:
            shadow = stream[(stream.index >= pending["shadow_start"]) & (stream.index < end)]
            ok = len(shadow) > 0
            if ok and policy.endswith("no gate"):
                promote = True
            else:
                promote = ok and should_promote(abs_err(champion, shadow), abs_err(pending["challenger"], shadow), MIN_GAIN)["promote"]
            if promote:
                champion, promotions, last_retrain = pending["challenger"], promotions + 1, end
            pending = None

        if not scored or pending:
            continue
        if policy == "scheduled":
            if end - last_retrain >= SCHEDULE_WEEKS * WEEK:
                champion, last_retrain = fit(recent_data(end)), end
                retrains, promotions = retrains + 1, promotions + 1
        elif policy != "none":
            s = signals(champion, start, frame)
            fired = s["psi"] > thr["psi"][s["month"]] if policy.startswith("psi") else s["rel_error"] > thr["rel_error"][s["month"]]
            if fired:
                pending = {"stage": "wait", "train_at": end + pd.Timedelta(days=WAIT_DAYS)}

    post = [(e, y) for s, e, y in served if s >= DRIFT_START]
    e_post, y_post = np.concatenate([e for e, _ in post]), np.concatenate([y for _, y in post])
    return {"MAE after drift start": e_post.mean(), "relative error": e_post.sum() / y_post.sum(),
            "retrains": retrains, "promotions": promotions}


if __name__ == "__main__":
    thr = calibrate()
    print("Per-month thresholds from 2009 (relative error | PSI):")
    print(pd.DataFrame(thr).round(3).T.to_string(), "\n")
    scenarios = {
        "no drift (control)": prod,
        "sudden +50% scale-up": make_drifted_prod("sudden", DRIFT_START, magnitude=0.5),
        "shift: routine 3h later": make_drifted_prod("shift", DRIFT_START),
    }
    for name, stream in scenarios.items():
        rows = [{"policy": p, **simulate(stream, p, thr)} for p in POLICIES]
        print(f"=== {name} (scored from {DRIFT_START.date()}) ===")
        print(pd.DataFrame(rows).round(3).to_string(index=False), "\n")
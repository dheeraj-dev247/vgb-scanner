#!/usr/bin/env python3
"""
Daily scanner for the Volume Gainer Breakout (ORB on Stocks in Play, middle-of-range stop).

Run after 9:30 IST. Downloads ~30 days of 5-minute data from Yahoo for the F&O universe,
picks today's stock and writes signals/<date>.json and signals/latest.json.
Run again after 15:30 to record how the trade ended.

Rules (same as the backtest, orb_backtest.py --stop-mode mid --last-entry 11:00):
  * Opening range = 9:15-9:30. Relative volume = range volume / avg range volume of the last 14 days.
  * Pick the highest relative volume (>= 1.0) F&O stock priced >= Rs 50.
  * Direction: 9:30 price above the 9:15 open -> BUY, below -> SELL.
  * Entry 5 paise beyond the range high (buy) / low (sell). Stop = middle of the range.
  * Entry valid until 11:00. Exit at the close (3:20). One trade a day.
"""
import json, os, sys
from datetime import datetime, time, timezone, timedelta
import numpy as np
import pandas as pd
from backtest_setup import SECTORS, NIFTY50, load_yahoo, charges

IST = timezone(timedelta(hours=5, minutes=30))
TICK = 0.05
RISKS = [100, 200, 500, 1000]           # quantity shown for each risk amount
LEVERAGE = 5                            # position cap = 5 x (risk x 100) i.e. risk = 1% of capital


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "signals"
    now = datetime.now(IST)
    symbols = sorted(set(NIFTY50) | {s for v in SECTORS.values() for s in v})
    data = load_yahoo(symbols, 30)
    if not data:
        sys.exit("no data")
    today = max(df.index.max().date() for df in data.values())
    last_bar = max(df.index.max() for df in data.values())
    result = dict(date=str(today), generated_at=now.strftime("%Y-%m-%d %H:%M IST"),
                  data_as_of=(last_bar + pd.Timedelta(minutes=5)).strftime("%H:%M"),
                  rules="Top relative-volume F&O stock at 9:30, 15-min breakout, stop at middle, exit 3:20")

    rows = []
    for s, df in data.items():
        df = df.copy()
        df["date"] = df.index.date
        orw = df[df.index.time < time(9, 30)]
        g = orw.groupby("date")
        f = pd.DataFrame({"o": g["open"].first(), "h": g["high"].max(), "l": g["low"].min(),
                          "c": g["close"].last(), "v": g["volume"].sum(), "n": g.size()})
        f["rv"] = f.v / f.v.rolling(14).mean().shift(1)
        prev_close = df.groupby("date")["close"].last().shift(1)
        if today not in f.index or f.loc[today, "n"] < 3:
            continue
        r = f.loc[today]
        if not (r.rv >= 1.0) or r.c < 50 or r.c == r.o:
            continue
        rows.append(dict(symbol=s, relvol=round(float(r.rv), 2), side="BUY" if r.c > r.o else "SELL",
                         open=round(float(r.o), 2), high=round(float(r.h), 2), low=round(float(r.l), 2),
                         price_930=round(float(r.c), 2),
                         change_pct=round(float((r.c / prev_close.get(today) - 1) * 100), 2) if prev_close.get(today) else None,
                         _df=df[df["date"] == today]))

    if not rows:
        result.update(status="no_signal",
                      message="Opening range not complete yet, market closed, or no stock with relative volume >= 1.")
        return write(result, out_dir)

    rows.sort(key=lambda x: x["relvol"], reverse=True)
    result["candidates"] = [{k: v for k, v in r.items() if k != "_df"} for r in rows[:8]]
    p = rows[0]
    side = 1 if p["side"] == "BUY" else -1
    mid = round(round((p["high"] + p["low"]) / 2 / TICK) * TICK, 2)
    entry = round(p["high"] + TICK, 2) if side > 0 else round(p["low"] - TICK, 2)
    risk_ps = abs(entry - mid)
    sizes = []
    for rk in RISKS:
        q = int(min(rk / risk_ps, rk * 100 * LEVERAGE / entry)) if risk_ps > 0 else 0
        sizes.append(dict(risk=rk, capital=rk * 100, qty=q, position_value=round(q * entry), actual_risk=round(q * risk_ps, 2)))
    limit = round(entry * (1.001 if side > 0 else 0.999), 2)
    pick = {k: v for k, v in p.items() if k != "_df"}
    pick.update(entry_trigger=entry, entry_limit=limit, stop=mid, risk_per_share=round(risk_ps, 2), sizes=sizes)

    # follow the day so far
    day = p["_df"][p["_df"].index.time >= time(9, 30)]
    status, fill, t_in, exit_px, t_out, how = "waiting_for_breakout", None, None, None, None, None
    for ts, b in day.iterrows():
        tt = ts.time()
        if fill is None:
            if tt >= time(11, 0):
                status = "cancelled_no_breakout"
                break
            if (b.high >= entry) if side > 0 else (b.low <= entry):
                fill = max(entry, b.open) if side > 0 else min(entry, b.open)
                t_in = ts
                status = "in_trade"
            else:
                continue
        if (b.low <= mid) if side > 0 else (b.high >= mid):
            exit_px, t_out, how, status = (min(mid, b.open) if side > 0 else max(mid, b.open)), ts, "stop", "stopped_out"
            break
        if tt >= time(15, 15):
            exit_px, t_out, how, status = b.close, ts, "close", "closed_at_eod"
            break
    last = day.iloc[-1] if len(day) else None
    pick["last_price"] = round(float(last.close), 2) if last is not None else None
    pick["status"] = status
    if fill is not None:
        pick["filled_at"] = round(float(fill), 2)
        pick["entry_time"] = (t_in + pd.Timedelta(minutes=5)).strftime("%H:%M")
        px = exit_px if exit_px is not None else pick["last_price"]
        q = sizes[1]["qty"]                       # Rs 200 risk reference
        gross = side * (px - fill) * q
        bv, sv = (fill * q, px * q) if side > 0 else (px * q, fill * q)
        net = gross - charges(bv, sv, 2)
        pick["pnl_200_risk"] = dict(qty=q, price_used=round(float(px), 2), gross=round(float(gross), 2),
                                    net=round(float(net), 2), r_multiple=round(float(gross / (risk_ps * q)), 2) if q else None,
                                    final=exit_px is not None)
        if exit_px is not None:
            pick["exit_price"] = round(float(exit_px), 2)
            pick["exit_time"] = (t_out + pd.Timedelta(minutes=5)).strftime("%H:%M")
            pick["exit_reason"] = how
    result.update(status=status, pick=pick)
    write(result, out_dir)


def write(result, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "days.json")
    try:
        days = json.load(open(path))
    except Exception:
        days = []
    days = [d for d in days if d.get("date") != result["date"]] + [json.loads(json.dumps(result, default=str))]
    days.sort(key=lambda d: d["date"], reverse=True)
    with open(path, "w") as f:
        json.dump(days[:400], f, indent=1, default=str)
    for name in (f"{result['date']}.json", "latest.json"):
        with open(os.path.join(out_dir, name), "w") as f:
            json.dump(result, f, indent=2, default=str)
    print(json.dumps(result, indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()

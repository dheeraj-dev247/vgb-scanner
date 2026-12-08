#!/usr/bin/env python3
"""
Compare entry styles and exit rules for the Volume Gainer Breakout over the last ~58 days
(Yahoo's limit for 5-minute data).

Stock pick is identical for every variant: highest relative volume F&O stock at 9:30, direction from
the official day open (Yahoo daily bar, used only if it lies inside the opening range, else the first
5-min bar open).

Entries (long shown; short is the mirror image)
  breakout  : buy stop 5 paise above the 9:15-9:30 high, valid until 11:00, stop = middle of range  (current rule)
  market930 : buy at the open of the 9:30 bar, stop = range low
  pullback  : buy limit at the middle of the range, valid until 11:00, stop = range low

Exits
  close  : stop or 3:20 close (current rule)
  tgt1   : stop or target at 1R, else 3:20 close
  tgt2   : stop or target at 2R, else 3:20 close
  be     : stop; after a bar reaches +1R the stop moves to the entry price; else 3:20 close

Rules of thumb used: if stop and target are both inside one bar the STOP is assumed to hit first.
Gaps fill at the bar open. Position size = Rs 200 risk, capped at 5x leverage on Rs 20,000.
Costs come from backtest_setup.charges (edit there if your brokerage differs).

Usage: python compare_entries.py [out_dir] [days]
"""
import json, os, sys
from datetime import time
import numpy as np
import pandas as pd
from backtest_setup import SECTORS, NIFTY50, load_yahoo, charges

TICK = 0.05
RISK = 200
LEVERAGE = 5
ENTRIES = ["breakout", "market930", "pullback"]
EXITS = ["close", "tgt1", "tgt2", "be"]


def load_daily_opens(symbols, days):
    import yfinance as yf
    out = {}
    syms = [s + ".NS" for s in symbols]
    for i in range(0, len(syms), 40):
        chunk = syms[i:i + 40]
        try:
            raw = yf.download(chunk, period=f"{days + 10}d", interval="1d", group_by="ticker",
                              auto_adjust=False, threads=True, progress=False)
        except Exception as e:
            print(f"[warn] daily download failed: {e}", file=sys.stderr)
            continue
        for y in chunk:
            try:
                d = raw[y] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d.dropna(subset=["Open"])
                for ts, row in d.iterrows():
                    out[(y[:-3], ts.date())] = float(row["Open"])
            except Exception:
                pass
    return out


def fill_entry(bars, side, kind, rng_hi, rng_lo):
    """Return (index_in_bars, fill_price, stop) or None."""
    mid = round(round((rng_hi + rng_lo) / 2 / TICK) * TICK, 2)
    if kind == "market930":
        b = bars.iloc[0]
        fill = float(b.open)
        stop = rng_lo if side > 0 else rng_hi
        return 0, fill, stop
    if kind == "breakout":
        trig = round(rng_hi + TICK, 2) if side > 0 else round(rng_lo - TICK, 2)
        stop = mid
    else:  # pullback
        trig = mid
        stop = rng_lo if side > 0 else rng_hi
    for i, (ts, b) in enumerate(bars.iterrows()):
        if ts.time() >= time(11, 0):
            return None
        if kind == "breakout":
            if (b.high >= trig) if side > 0 else (b.low <= trig):
                return i, (max(trig, float(b.open)) if side > 0 else min(trig, float(b.open))), stop
        else:
            if (b.low <= trig) if side > 0 else (b.high >= trig):
                return i, (min(trig, float(b.open)) if side > 0 else max(trig, float(b.open))), stop
    return None


def play_exit(bars, i0, side, fill, stop, rule):
    risk = abs(fill - stop)
    k = {"tgt1": 1.0, "tgt2": 2.0}.get(rule)
    target = fill + side * k * risk if k else None
    cur_stop = stop
    be_armed = False
    for j in range(i0, len(bars)):
        ts, b = bars.index[j], bars.iloc[j]
        o, h, l, c = float(b.open), float(b.high), float(b.low), float(b.close)
        if rule == "be" and be_armed:
            cur_stop = fill
        if (l <= cur_stop) if side > 0 else (h >= cur_stop):
            px = min(cur_stop, o) if side > 0 else max(cur_stop, o)
            return px, "stop"
        if target is not None and ((h >= target) if side > 0 else (l <= target)):
            px = max(target, o) if side > 0 else min(target, o)
            return px, "target"
        if rule == "be" and ((h >= fill + risk) if side > 0 else (l <= fill - risk)):
            be_armed = True
        if ts.time() >= time(15, 15):
            return c, "close"
    return float(bars.iloc[-1].close), "close"


def trade(bars, side, kind, rule, rng_hi, rng_lo):
    ent = fill_entry(bars, side, kind, rng_hi, rng_lo)
    if ent is None:
        return None
    i0, fill, stop = ent
    risk = abs(fill - stop)
    wrong_side = (fill <= stop) if side > 0 else (fill >= stop)
    if risk <= 0 or wrong_side:
        return None
    q = int(min(RISK / risk, RISK * 100 * LEVERAGE / fill))
    if q < 1:
        return None
    px, how = play_exit(bars, i0, side, fill, stop, rule)
    gross = side * (px - fill) * q
    bv, sv = (fill * q, px * q) if side > 0 else (px * q, fill * q)
    net = gross - charges(bv, sv, 2)
    return dict(fill=round(fill, 2), stop=round(stop, 2), exit=round(px, 2), how=how, qty=q,
                r=round(side * (px - fill) / risk, 3), gross=round(gross, 2), net=round(net, 2))


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "signals"
    days_n = int(sys.argv[2]) if len(sys.argv) > 2 else 58
    symbols = sorted(set(NIFTY50) | {s for v in SECTORS.values() for s in v})
    data = load_yahoo(symbols, days_n)
    if not data:
        sys.exit("no data")
    daily_open = load_daily_opens(symbols, days_n)

    # opening-range features per symbol/day
    feats = {}
    for s, df in data.items():
        df = df.copy()
        df["date"] = df.index.date
        orw = df[df.index.time < time(9, 30)]
        g = orw.groupby("date")
        f = pd.DataFrame({"o": g["open"].first(), "h": g["high"].max(), "l": g["low"].min(),
                          "c": g["close"].last(), "v": g["volume"].sum(), "n": g.size()})
        f["rv"] = f.v / f.v.rolling(14).mean().shift(1)
        feats[s] = (df, f)

    all_days = sorted({d for _, f in feats.values() for d in f.index})
    results = {(e, x): [] for e in ENTRIES for x in EXITS}
    log = []
    flips = 0
    for d in all_days:
        rows = []
        for s, (df, f) in feats.items():
            if d not in f.index or f.loc[d, "n"] < 3:
                continue
            r = f.loc[d]
            if not (r.rv >= 1.0) or r.c < 50:
                continue
            o5 = float(r.o)
            off = daily_open.get((s, d))
            o = off if (off is not None and r.l - 0.01 <= off <= r.h + 0.01) else o5
            if r.c == o:
                continue
            rows.append((float(r.rv), s, o, o5, r))
        if not rows:
            continue
        rows.sort(key=lambda x: x[0], reverse=True)
        rv, s, o, o5, r = rows[0]
        side = 1 if r.c > o else -1
        if (1 if r.c > o5 else -1) != side:
            flips += 1
        bars = feats[s][0]
        bars = bars[(bars["date"] == d) & (bars.index.time >= time(9, 30))]
        if len(bars) < 10:
            continue
        entry_log = dict(date=str(d), symbol=s, side="BUY" if side > 0 else "SELL", relvol=round(rv, 2))
        for e in ENTRIES:
            for x in EXITS:
                t = trade(bars, side, e, x, float(r.h), float(r.l))
                if t:
                    results[(e, x)].append(dict(date=str(d), symbol=s, **t))
                if x == "close":
                    entry_log[e] = t
        log.append(entry_log)

    n_days = len(log)
    table = []
    for e in ENTRIES:
        for x in EXITS:
            t = results[(e, x)]
            net = [z["net"] for z in t]
            rs = [z["r"] for z in t]
            eq = np.cumsum(net) if net else np.array([0.0])
            dd = float((eq - np.maximum.accumulate(eq)).min()) if len(eq) else 0.0
            table.append(dict(entry=e, exit=x, days=n_days, trades=len(t),
                              win_rate=round(100 * sum(1 for v in net if v > 0) / len(t), 1) if t else None,
                              avg_r=round(float(np.mean(rs)), 3) if rs else None,
                              total_net_rs=round(float(sum(net)), 0),
                              worst_day_rs=round(float(min(net)), 0) if net else None,
                              max_drawdown_rs=round(dd, 0)))
    summary = dict(period=f"{log[0]['date']} to {log[-1]['date']}" if log else None, days=n_days,
                   direction_flipped_by_official_open=flips, risk_per_trade=RISK, table=table)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "entry_comparison.json"), "w") as fh:
        json.dump(dict(summary=summary, per_day=log, trades={f"{e}/{x}": v for (e, x), v in results.items()},
                       ), fh, indent=1, default=str)
    print(f"Period {summary['period']}, {n_days} days, risk Rs {RISK}/trade; "
          f"{flips} day(s) where the official open changed BUY/SELL vs the 5-min bar open")
    print(f"{'entry':<10}{'exit':<7}{'trades':>7}{'win%':>7}{'avgR':>8}{'net Rs':>9}{'worst':>8}{'maxDD':>8}")
    for t in table:
        print(f"{t['entry']:<10}{t['exit']:<7}{t['trades']:>7}{str(t['win_rate']):>7}{str(t['avg_r']):>8}"
              f"{t['total_net_rs']:>9.0f}{str(t['worst_day_rs']):>8}{t['max_drawdown_rs']:>8.0f}")


if __name__ == "__main__":
    main()

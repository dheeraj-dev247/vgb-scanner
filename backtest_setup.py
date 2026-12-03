#!/usr/bin/env python3
"""
Backtest of the "smallest stop-loss" intraday volume setup (Kushal Varshney interview).

Rules implemented (see the Execution Plan doc):
  1. 9:25  Market bias   : Nifty 50 advances vs declines (price at 9:25 vs previous close).
  2. 9:25  Sector        : sector with the biggest average move in the bias direction.
  3. 9:30  Stocks        : F&O stocks of that sector moving in the bias direction, not more
                           than MAX_MOVE (5%) already; take the strongest MAX_STOCKS of them.
  4. Setup (5-min chart) : ignore first 3 candles (9:15-9:30) but note their lowest volume.
                           Signal = candle of OPPOSITE colour to the trade whose volume is the
                           LOWEST OF THE DAY so far.
  5. Entry               : stop order beyond the signal candle (short: below its low,
                           long: above its high). Stop-loss = other end of the signal candle.
                           If unfilled and a newer valid signal appears, the order moves to it.
  6. Exit plan "half_cost": book 50% at 1:RR (default 1:2), move stop to cost, exit rest at 3:15.
     Exit plan "ema"      : same 50% at 1:RR, then for the rest exit beyond the high (short) /
                           low (long) of the first candle that closes on the wrong side of EMA10.
  7. Max 2 attempts per stock per day.

Conservative assumptions (state them when you read results):
  * If stop and target are both inside one candle, the STOP is assumed to hit first.
  * On the fill candle, if price also touches the stop, the trade is counted as stopped.
  * Gaps through a stop/trigger fill at the candle open.
  * Slippage of SLIP_TICKS ticks on every entry and stop exit.
  * Zerodha-style intraday equity charges are deducted (brokerage, STT, exchange, GST, stamp...).

Usage
  pip install yfinance pandas numpy
  python backtest_setup.py --source yahoo              # last ~59 days of 5-min data (Yahoo limit)
  python backtest_setup.py --source csv --csv-dir data # your own files: data/SYMBOL.csv
        CSV columns (any case): datetime (or date+time), open, high, low, close, volume
        Times must be IST, one row per 5-minute candle, labelled by candle START time.
"""
import argparse
import glob
import math
import os
import sys
from datetime import time

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Universe — EDIT THESE. F&O membership and Nifty 50 constituents change over time.
# Symbols are NSE symbols (no ".NS"; it is added automatically for Yahoo).
# --------------------------------------------------------------------------------------
SECTORS = {
    "IT":           ["TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM", "PERSISTENT", "COFORGE", "MPHASIS", "OFSS"],
    "PHARMA":       ["SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA", "ZYDUSLIFE", "GLENMARK", "ALKEM", "TORNTPHARM", "BIOCON"],
    "PRIVATE_BANK": ["HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "FEDERALBNK", "IDFCFIRSTB", "AUBANK"],
    "PSU_BANK":     ["SBIN", "BANKBARODA", "PNB", "CANBK", "UNIONBANK"],
    "AUTO":         ["MARUTI", "M&M", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO", "TVSMOTOR", "ASHOKLEY", "BHARATFORG", "MOTHERSON"],
    "FMCG":         ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR", "MARICO", "GODREJCP", "COLPAL", "TATACONSUM"],
    "METAL":        ["TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL", "SAIL", "JINDALSTEL", "NMDC", "NATIONALUM", "HINDZINC"],
    "REALTY":       ["DLF", "GODREJPROP", "OBEROIRLTY", "LODHA", "PHOENIXLTD", "PRESTIGE"],
    "ENERGY":       ["RELIANCE", "ONGC", "BPCL", "IOC", "NTPC", "POWERGRID", "TATAPOWER", "GAIL"],
    "MEDIA":        ["PVRINOX", "SUNTV"],
    "FIN_SERVICES": ["BAJFINANCE", "BAJAJFINSV", "SHRIRAMFIN", "CHOLAFIN", "HDFCLIFE", "SBILIFE", "MUTHOOTFIN"],
}

NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE",
    "BAJAJFINSV", "BEL", "BHARTIARTL", "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDIGO",
    "INFY", "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT", "M&M", "MARUTI", "MAXHEALTH",
    "NESTLEIND", "NTPC", "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SHRIRAMFIN", "SBIN",
    "SUNPHARMA", "TCS", "TATACONSUM", "TMPV", "TATASTEEL", "TECHM", "TITAN", "TRENT",
    "ULTRACEMCO", "WIPRO",
]

T_BIAS = time(9, 20)    # close of the 9:20 candle  = price at 9:25
T_PICK = time(9, 25)    # close of the 9:25 candle  = price at 9:30
T_SETUP_START = time(9, 30)


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------
def _clean(df):
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    df = df[(df.index.time >= time(9, 15)) & (df.index.time < time(15, 30))]
    df = df[~df.index.duplicated()].sort_index()
    return df


def load_yahoo(symbols, days):
    import yfinance as yf
    out = {}
    tick = {s: s + ".NS" for s in symbols}
    syms = list(tick.values())
    for i in range(0, len(syms), 40):
        chunk = syms[i:i + 40]
        raw = yf.download(chunk, period=f"{days}d", interval="5m", group_by="ticker",
                          auto_adjust=False, threads=True, progress=False)
        for y in chunk:
            try:
                d = raw[y] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d.copy()
                if d.index.tz is not None:
                    d.index = d.index.tz_convert("Asia/Kolkata").tz_localize(None)
                d = _clean(d)
                if len(d):
                    out[y[:-3]] = d
            except Exception:
                pass
    missing = sorted(set(symbols) - set(out))
    if missing:
        print(f"[warn] no data for {len(missing)} symbols: {', '.join(missing)}", file=sys.stderr)
    return out


def load_csv(folder):
    out = {}
    for f in glob.glob(os.path.join(folder, "*.csv")):
        sym = os.path.splitext(os.path.basename(f))[0].upper().replace(".NS", "")
        d = pd.read_csv(f)
        d.columns = [c.strip().lower() for c in d.columns]
        if "datetime" in d.columns:
            idx = pd.to_datetime(d["datetime"])
        elif "timestamp" in d.columns:
            idx = pd.to_datetime(d["timestamp"])
        elif "date" in d.columns and "time" in d.columns:
            idx = pd.to_datetime(d["date"].astype(str) + " " + d["time"].astype(str))
        else:
            idx = pd.to_datetime(d["date"])
        if getattr(idx.dt, "tz", None) is not None:
            idx = idx.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        d.index = pd.DatetimeIndex(idx)
        out[sym] = _clean(d)
    return out


# --------------------------------------------------------------------------------------
# Costs (approx. Zerodha intraday equity, 2025-26 rates — edit if yours differ)
# --------------------------------------------------------------------------------------
def charges(buy_val, sell_val, n_orders):
    turnover = buy_val + sell_val
    brokerage = min(20.0, 0.0003 * turnover / max(n_orders, 1)) * n_orders
    stt = 0.00025 * sell_val
    exch = 0.0000297 * turnover
    sebi = 0.000001 * turnover
    stamp = 0.00003 * buy_val
    gst = 0.18 * (brokerage + exch + sebi)
    return brokerage + stt + exch + sebi + stamp + gst


# --------------------------------------------------------------------------------------
# Single stock / single day simulation
# --------------------------------------------------------------------------------------
def simulate(day, side, a, sym, date, sector):
    """day: that day's candles with an 'ema' column. side: +1 long, -1 short."""
    trades = []
    times = day.index.time
    first3 = day[times < T_SETUP_START]
    if len(first3) < 3:
        return trades
    v0 = first3["volume"][first3["volume"] > 0]
    running_min = v0.min() if len(v0) else np.inf

    tick, slip = a.tick, a.slip_ticks * a.tick
    tp = (day["high"] + day["low"] + day["close"]) / 3
    vwap = (tp * day["volume"]).cumsum() / day["volume"].cumsum().replace(0, np.nan)
    pending = None          # dict(trigger, stop)
    pos = None
    attempts = 0
    done = False

    for ts, b in day[times >= T_SETUP_START].iterrows():
        t = ts.time()
        o, h, l, c, v, ema = b["open"], b["high"], b["low"], b["close"], b["volume"], b["ema"]

        # ---- 1. trigger pending order -------------------------------------------------
        if pos is None and pending is not None and not done:
            hit = (l <= pending["trigger"]) if side < 0 else (h >= pending["trigger"])
            if hit:
                if side < 0:
                    fill = min(pending["trigger"], o) - slip
                else:
                    fill = max(pending["trigger"], o) + slip
                stop = pending["stop"]
                risk_ps = abs(stop - fill)
                qty = int(min(a.risk / risk_ps, a.max_position / fill)) if risk_ps > 0 else 0
                attempts += 1
                if qty >= (1 if a.exit in ("hold", "hold_cost") else 2):
                    pos = dict(entry=fill, stop=stop, cur_stop=stop, risk_ps=risk_ps, qty=qty,
                               left=qty, target=fill + side * a.rr * risk_ps, half=False,
                               legs=[], t_in=ts, sig=pending["sig"])
                pending = None

        # ---- 2. manage open position --------------------------------------------------
        if pos is not None:
            if a.stop_on_close:
                stopped = (c >= pos["cur_stop"]) if side < 0 else (c <= pos["cur_stop"])
            else:
                stopped = (h >= pos["cur_stop"]) if side < 0 else (l <= pos["cur_stop"])
            if stopped:
                if a.stop_on_close:
                    px = c + slip if side < 0 else c - slip
                else:
                    px = (max(pos["cur_stop"], o) + slip) if side < 0 else (min(pos["cur_stop"], o) - slip)
                pos["legs"].append((px, pos["left"], "stop" if not pos["half"] else "cost/trail"))
                pos["left"] = 0
            else:
                tgt_hit = (l <= pos["target"]) if side < 0 else (h >= pos["target"])
                if a.exit in ("hold", "hold_cost"):
                    if a.exit == "hold_cost" and tgt_hit and not pos["half"]:
                        pos["half"] = True                         # flag only: no booking
                        pos["cur_stop"] = pos["entry"]
                elif not pos["half"] and tgt_hit:
                    q = pos["qty"] // 2
                    pos["legs"].append((pos["target"], q, f"1:{a.rr:g}"))
                    pos["left"] -= q
                    pos["half"] = True
                    pos["cur_stop"] = pos["entry"]            # cost stop
                if pos["half"] and a.exit == "ema":
                    wrong_side = (c > ema) if side < 0 else (c < ema)
                    if wrong_side:
                        trail = (h + tick) if side < 0 else (l - tick)
                        pos["cur_stop"] = min(pos["cur_stop"], trail) if side < 0 else max(pos["cur_stop"], trail)
                if t >= a.exit_t and pos["left"] > 0:
                    pos["legs"].append((c, pos["left"], a.exit_label))
                    pos["left"] = 0

            if pos["left"] == 0:
                pos["t_out"] = ts
                trades.append(_record(pos, side, sym, date, sector, attempts))
                lost = trades[-1]["gross_pnl"] < 0 and not pos["half"]
                pos = None
                if not lost or attempts >= a.max_attempts or t >= a.exit_t:
                    done = True

        # ---- 3. update day's lowest volume / new signal -------------------------------
        if v > 0 and v < running_min:
            running_min = v
            opposite = (c > o) if side < 0 else (c < o)
            vw = vwap.get(ts, np.nan)
            vwap_ok = (not a.vwap_filter) or (vw == vw and ((c < vw) if side < 0 else (c > vw)))
            if (opposite and pos is None and not done and attempts < a.max_attempts
                    and t < a.last_entry_t and vwap_ok):
                if side < 0:
                    trig = l - tick
                    stop = max(h + tick, trig * (1 + a.min_stop_pct / 100))
                else:
                    trig = h + tick
                    stop = min(l - tick, trig * (1 - a.min_stop_pct / 100))
                width = abs(stop - trig) / trig * 100
                if a.skip_stop_below <= width <= a.skip_stop_above:
                    pending = dict(trigger=trig, stop=round(stop / tick) * tick, sig=ts)
                else:
                    pending = None

        if pending is not None and t >= a.last_entry_t:
            pending = None
        if done and pos is None:
            break

    if pos is not None:   # data ended before 3:15 — close at last close
        pos["legs"].append((day["close"].iloc[-1], pos["left"], "eod"))
        pos["t_out"] = day.index[-1]
        trades.append(_record(pos, side, sym, date, sector, attempts))
    return trades


def _record(pos, side, sym, date, sector, attempt):
    entry, qty = pos["entry"], pos["qty"]
    gross = sum(side * (px - entry) * q for px, q, _ in pos["legs"])
    exit_val = sum(px * q for px, q, _ in pos["legs"])
    entry_val = entry * qty
    buy_val, sell_val = (entry_val, exit_val) if side > 0 else (exit_val, entry_val)
    cost = charges(buy_val, sell_val, 1 + len(pos["legs"]))
    risk_rs = pos["risk_ps"] * qty
    avg_exit = exit_val / qty
    return dict(
        date=date, sector=sector, symbol=sym, side="LONG" if side > 0 else "SHORT", attempt=attempt,
        signal_candle=pos["sig"].strftime("%H:%M"), entry_time=pos["t_in"].strftime("%H:%M"),
        exit_time=(pos["t_out"] + pd.Timedelta(minutes=5)).strftime("%H:%M"),
        entry=round(entry, 2), stop=round(pos["stop"], 2), stop_pct=round(100 * pos["risk_ps"] / entry, 3),
        qty=qty, avg_exit=round(avg_exit, 2), exits=" | ".join(f"{r}@{px:.2f}x{q}" for px, q, r in pos["legs"]),
        risk_rs=round(risk_rs, 2), gross_pnl=round(gross, 2), charges=round(cost, 2),
        net_pnl=round(gross - cost, 2), R_gross=round(gross / risk_rs, 2), R_net=round((gross - cost) / risk_rs, 2),
    )


# --------------------------------------------------------------------------------------
# Daily selection (bias -> sector -> stocks)
# --------------------------------------------------------------------------------------
def price_at(df, date, t):
    try:
        return df.loc[pd.Timestamp.combine(date, t), "close"]
    except KeyError:
        return np.nan


def run(data, a):
    for s, df in data.items():
        df["ema"] = df["close"].ewm(span=10, adjust=False).mean()
        df["date"] = df.index.date
    prev_close = {s: df.groupby("date")["close"].last().shift(1) for s, df in data.items()}
    all_dates = sorted({d for df in data.values() for d in df["date"].unique()})[1:]

    trades, days_log = [], []
    for date in all_dates:
        def pct(sym, t):
            if sym not in data or date not in prev_close[sym].index:
                return np.nan
            pc = prev_close[sym].get(date, np.nan)
            return price_at(data[sym], date, t) / pc - 1 if pc and pc == pc else np.nan

        moves = [pct(s, T_BIAS) for s in NIFTY50]
        adv = sum(m > 0 for m in moves if m == m)
        dec = sum(m < 0 for m in moves if m == m)
        if adv + dec < 10 or adv == dec:
            days_log.append(dict(date=date, adv=adv, dec=dec, bias="none"))
            continue
        side = -1 if dec > adv else 1
        if max(adv, dec) / (adv + dec) < a.min_breadth or (a.side_only and a.side_only != ("SHORT" if side < 0 else "LONG")):
            days_log.append(dict(date=date, adv=adv, dec=dec, bias="filtered"))
            continue

        sec_move = {}
        for sec, syms in SECTORS.items():
            m = [pct(s, T_BIAS) for s in syms]
            m = [x for x in m if x == x]
            if m:
                sec_move[sec] = float(np.mean(m))
        if not sec_move:
            continue
        sector = min(sec_move, key=sec_move.get) if side < 0 else max(sec_move, key=sec_move.get)
        if np.sign(sec_move[sector]) != side or abs(sec_move[sector]) * 100 < a.min_sector_move:
            days_log.append(dict(date=date, adv=adv, dec=dec, bias="short" if side < 0 else "long",
                                 sector=sector, note="sector not moving in bias direction"))
            continue

        cands = []
        for s in SECTORS[sector]:
            m = pct(s, T_PICK)
            if m == m and np.sign(m) == side and abs(m) <= a.max_move:
                cands.append((abs(m), s))
        picks = [s for _, s in sorted(cands, reverse=True)[:a.max_stocks]]
        days_log.append(dict(date=date, adv=adv, dec=dec, bias="short" if side < 0 else "long",
                             sector=sector, sector_move_pct=round(100 * sec_move[sector], 2),
                             stocks=",".join(picks)))
        for s in picks:
            day = data[s][data[s]["date"] == date]
            trades += simulate(day, side, a, s, date, sector)
    return pd.DataFrame(trades), pd.DataFrame(days_log)


def summarize(tr, label):
    if tr.empty:
        return f"\n=== {label} ===\nNo trades.\n"
    eq = tr["net_pnl"].cumsum()
    dd = (eq - eq.cummax()).min()
    wins = tr[tr["net_pnl"] > 0]
    losses = tr[tr["net_pnl"] <= 0]
    pf = wins["net_pnl"].sum() / -losses["net_pnl"].sum() if len(losses) and losses["net_pnl"].sum() < 0 else float("inf")
    lines = [
        f"\n=== {label} ===",
        f"Trades                 : {len(tr)}  on {tr['date'].nunique()} days",
        f"Win rate (net > 0)     : {100 * len(wins) / len(tr):.1f}%",
        f"Avg R  gross / net     : {tr['R_gross'].mean():.2f} / {tr['R_net'].mean():.2f}",
        f"Median stop size       : {tr['stop_pct'].median():.3f}% of price",
        f"Gross P&L              : Rs {tr['gross_pnl'].sum():,.0f}",
        f"Charges                : Rs {tr['charges'].sum():,.0f}",
        f"Net P&L                : Rs {tr['net_pnl'].sum():,.0f}",
        f"Profit factor (net)    : {pf:.2f}",
        f"Max drawdown (net)     : Rs {dd:,.0f}",
        f"Best / worst trade (R) : {tr['R_net'].max():.2f} / {tr['R_net'].min():.2f}",
        f"Trades reaching 1:2    : {100 * tr['exits'].str.contains('1:').mean():.1f}%",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["yahoo", "csv"], default="yahoo")
    p.add_argument("--csv-dir", default="data")
    p.add_argument("--days", type=int, default=59, help="Yahoo keeps only ~60 days of 5-min data")
    p.add_argument("--risk", type=float, default=1000, help="Rs risked per trade")
    p.add_argument("--max-position", type=float, default=500000, help="cap on position value (Rs)")
    p.add_argument("--rr", type=float, default=2.0, help="book half at 1:RR")
    p.add_argument("--max-move", type=float, default=0.05, help="skip stocks already moved more than this")
    p.add_argument("--max-stocks", type=int, default=2)
    p.add_argument("--max-attempts", type=int, default=2)
    p.add_argument("--last-entry", default="14:30", help="no new entries after this time")
    p.add_argument("--tick", type=float, default=0.05)
    p.add_argument("--slip-ticks", type=float, default=1)
    p.add_argument("--out", default="results")
    p.add_argument("--exit-time", default="15:15", help="time-exit (15:15, or 15:30 = market close)")
    p.add_argument("--modes", default="half_cost,ema", help="comma list of: half_cost, ema, hold, hold_cost")
    p.add_argument("--min-breadth", type=float, default=0.0, help="skip day unless max(adv,dec)/(adv+dec) >= this, e.g. 0.6")
    p.add_argument("--min-stop-pct", type=float, default=0.0, help="widen stop to at least this % of price, e.g. 0.3")
    p.add_argument("--vwap-filter", action="store_true", help="short only below VWAP, long only above VWAP at signal")
    p.add_argument("--side-only", default="", help="LONG or SHORT to trade one side only")
    p.add_argument("--skip-stop-below", type=float, default=0.0, help="skip signals whose stop is tighter than this % of price")
    p.add_argument("--skip-stop-above", type=float, default=99.0, help="skip signals whose stop is wider than this % of price")
    p.add_argument("--stop-on-close", action="store_true", help="stop out only when a candle CLOSES beyond the stop (exit at that close)")
    p.add_argument("--min-sector-move", type=float, default=0.0, help="skip day unless chosen sector moved at least this % at 9:25")
    p.add_argument("--save-data", default="", help="folder to save the downloaded 5-min data as CSVs")
    a = p.parse_args()
    hh, mm = map(int, a.last_entry.split(":"))
    a.last_entry_t = time(hh, mm)
    eh, em = map(int, a.exit_time.split(":"))
    em -= 5                                   # exit at the close of the candle ending at exit-time
    if em < 0:
        eh, em = eh - 1, em + 60
    a.exit_t, a.exit_label = time(eh, em), a.exit_time

    symbols = sorted(set(NIFTY50) | {s for v in SECTORS.values() for s in v})
    data = load_yahoo(symbols, a.days) if a.source == "yahoo" else load_csv(a.csv_dir)
    if not data:
        sys.exit("No data loaded.")
    if a.save_data:
        os.makedirs(a.save_data, exist_ok=True)
        for sym, df in data.items():
            df.rename_axis("datetime").to_csv(os.path.join(a.save_data, f"{sym}.csv"))
    print(f"Loaded {len(data)} symbols, "
          f"{min(d.index.min() for d in data.values()).date()} to {max(d.index.max() for d in data.values()).date()}")

    os.makedirs(a.out, exist_ok=True)
    report = []
    for mode in a.modes.split(","):
        a.exit = mode
        tr, days = run({k: v.copy() for k, v in data.items()}, a)
        tr.to_csv(os.path.join(a.out, f"trades_{mode}.csv"), index=False)
        if mode == a.modes.split(",")[0]:
            days.to_csv(os.path.join(a.out, "daily_selection.csv"), index=False)
        label = {"half_cost": f"50% at 1:{a.rr:g}, rest cost-stop to {a.exit_time}",
                 "ema": f"50% at 1:{a.rr:g}, rest trailed on EMA10",
                 "hold": f"Full qty, original stop only, exit {a.exit_time}",
                 "hold_cost": f"Full qty, stop to cost at 1:{a.rr:g}, exit {a.exit_time}"}[mode]
        report.append(summarize(tr, label))
    text = "".join(report)
    print(text)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(text)
    print(f"Files written to ./{a.out}/  (trades_half_cost.csv, trades_ema.csv, daily_selection.csv, summary.txt)")


if __name__ == "__main__":
    main()

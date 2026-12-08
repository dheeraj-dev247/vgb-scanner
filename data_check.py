#!/usr/bin/env python3
"""Cross-check Yahoo 5-minute candles against Yahoo daily candles for every F&O stock and day.
Usage: python data_check.py [out_dir] [days]"""
import json, os, sys
import pandas as pd
from backtest_setup import SECTORS, NIFTY50, load_yahoo
from compare_entries import load_daily_opens  # reuse symbol handling only


def daily_ohlc(symbols, days):
    import yfinance as yf
    out = {}
    syms = [s + ".NS" for s in symbols]
    for i in range(0, len(syms), 40):
        chunk = syms[i:i + 40]
        raw = yf.download(chunk, period=f"{days + 10}d", interval="1d", group_by="ticker",
                          auto_adjust=False, threads=True, progress=False)
        for y in chunk:
            try:
                d = raw[y].dropna(subset=["Open"])
                for ts, r in d.iterrows():
                    out[(y[:-3], ts.date())] = dict(o=float(r.Open), h=float(r.High), l=float(r.Low), c=float(r.Close))
            except Exception:
                pass
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 58
    symbols = sorted(set(NIFTY50) | {s for v in SECTORS.values() for s in v})
    data = load_yahoo(symbols, days)
    daily = daily_ohlc(symbols, days)
    rows = []
    for s, df in data.items():
        df = df.copy(); df["date"] = df.index.date
        for d, g in df.groupby("date"):
            k = daily.get((s, d))
            if not k or len(g) < 60:
                continue
            f = lambda a, b: abs(a / b - 1) * 100
            rows.append(dict(symbol=s, date=str(d), open_pct=f(g.open.iloc[0], k["o"]), high_pct=f(g.high.max(), k["h"]),
                             low_pct=f(g.low.min(), k["l"]), close_pct=f(g.close.iloc[-1], k["c"]),
                             open5=float(g.open.iloc[0]), open_daily=k["o"]))
    t = pd.DataFrame(rows)
    lines = [f"{len(t)} stock-days compared across {t.symbol.nunique()} stocks, {t.date.min()} to {t.date.max()}"]
    for col in ["open_pct", "high_pct", "low_pct", "close_pct"]:
        lines.append(f"{col[:-4]:>6}: differs >0.3% on {100*(t[col]>0.3).mean():.1f}% of stock-days, "
                     f">1% on {100*(t[col]>1).mean():.1f}%, median diff {t[col].median():.3f}%")
    bad = t[t.open_pct > 0.5].sort_values("open_pct", ascending=False)
    lines.append(f"First-candle open off by >0.5%: {len(bad)} stock-days ({100*len(bad)/len(t):.1f}%)")
    lines.append("Worst 15 opens:")
    for _, r in bad.head(15).iterrows():
        lines.append(f"  {r.date} {r.symbol:<12} 5m-bar open {r.open5:.2f} vs daily open {r.open_daily:.2f} ({r.open_pct:.2f}%)")
    # picked stocks
    try:
        picks = json.load(open(os.path.join(out_dir, "entry_comparison.json")))["per_day"]
        pk = pd.DataFrame(picks)[["date", "symbol"]].merge(t, on=["date", "symbol"])
        lines.append(f"Picked stocks ({len(pk)} days): open off >0.5% on {(pk.open_pct>0.5).sum()}, "
                     f"high off >0.5% on {(pk.high_pct>0.5).sum()}, low off >0.5% on {(pk.low_pct>0.5).sum()}")
        lines.append(pk[(pk.open_pct > 0.5) | (pk.high_pct > 0.5) | (pk.low_pct > 0.5)][["date", "symbol", "open_pct", "high_pct", "low_pct"]].round(2).to_string(index=False))
    except Exception as e:
        lines.append(f"[picked-stock check skipped: {e}]")
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "data_check.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

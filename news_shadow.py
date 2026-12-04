#!/usr/bin/env python3
"""
NEWS SHADOW TEST - would Bot 1 do better trading the morning's good-news stocks?

DISCLAIMER: Independent personal project. Not tied to any employer or agency.
Public market data (Alpaca IEX bars) and public news headlines only; paper money only.
No internal, personal or protected data (no SSNs/PHI). Research estimate, not advice.

HOW IT WORKS (nothing here places an order - live bots are untouched)
  Every weekday before the open, Claude reads the Wall Street / Nasdaq news and writes
  5 stocks with clearly positive news to state/news_shadow_picks.csv (group = news),
  plus Bot 1's current watchlist that day (group = current). The commit time on GitHub
  proves the picks were made before the market opened.

  This script then scores every finished day the same way for both groups and SPY:
    buy  : open of the 9:45 ET bar (Bot 1 makes no buys before 9:45)
    stop : -2% (Bot 1's real stop). If a bar opens below the stop, sell at that open.
    sell : close of the 15:45 bar if the stop never hit
    cost : 0.03% per side, like the other backtests
  Same-day exits for everyone, so the comparison is fair. (Bot 1 can hold winners
  overnight; that is left out here on purpose - it would add noise, not fairness.)

  It also records the GAP (9:30 open vs previous close): how much of the news move
  had already happened before Bot 1 could buy. The 3-year news backtest found this
  gap was about +1% for strong-news stocks - the main reason news picks had no edge.

Usage:
  python news_shadow.py                 # score all unscored finished days, write summary
"""
import argparse, os
from datetime import datetime, timedelta, time as dtime
from pathlib import Path

import pandas as pd

ET = 'America/New_York'
STOP = -0.02
COST_PER_SIDE = 0.0003
ENTRY_T = dtime(9, 45)
LAST_T = dtime(15, 45)

STATE = Path(__file__).with_name('state')
PICKS = STATE / 'news_shadow_picks.csv'
RESULTS = STATE / 'news_shadow_results.csv'
SUMMARY = STATE / 'news_shadow_summary.txt'


def simulate_day(bars: pd.DataFrame, prev_close: float):
    """bars: one day's 15-min bars indexed by ET timestamp, columns open/high/low/close.
    Returns dict(gap, entry, exit, reason, ret) or None if there is no 9:45 bar."""
    day = bars[(bars.index.time >= dtime(9, 30)) & (bars.index.time <= LAST_T)].sort_index()
    if day.empty:
        return None
    first = day.iloc[0]
    gap = (first['open'] / prev_close - 1) if prev_close and day.index[0].time() == dtime(9, 30) else float('nan')
    after = day[day.index.time >= ENTRY_T]
    if after.empty or after.index[0].time() != ENTRY_T:
        return None
    entry = float(after.iloc[0]['open'])
    stop_px = entry * (1 + STOP)
    exit_px, reason = float(after.iloc[-1]['close']), 'CLOSE'
    for i, (_, b) in enumerate(after.iterrows()):
        if i > 0 and b['open'] <= stop_px:          # opened below the stop: sold at the open
            exit_px, reason = float(b['open']), 'STOP_GAP'
            break
        if b['low'] <= stop_px:
            exit_px, reason = stop_px, 'STOP'
            break
    ret = exit_px / entry - 1 - 2 * COST_PER_SIDE
    return {'gap': gap, 'entry': entry, 'exit': exit_px, 'reason': reason, 'ret': ret}


def summarize(res: pd.DataFrame) -> str:
    if res.empty:
        return 'No finished days scored yet.'
    lines = []
    days = sorted(res['date'].unique())
    lines.append(f'NEWS SHADOW TEST  {days[0]} -> {days[-1]}  ({len(days)} trading days)')
    lines.append('Same rules for every group: buy 9:45 ET, -2% stop, sell 15:45, 0.03% cost per side.')
    daily = res.groupby(['date', 'group'])['ret'].mean().unstack()
    for g in ['news', 'current', 'SPY']:
        if g not in res['group'].unique():
            continue
        r = res[res['group'] == g]
        growth = (1 + daily[g].dropna()).prod() - 1
        gap = r['gap'].mean()
        lines.append(f'{g:8s} trades {len(r):4d} | hit {100 * (r.ret > 0).mean():5.1f}% | avg/trade {100 * r.ret.mean():+6.2f}% '
                     f'| equal-weight total {100 * growth:+6.2f}% | avg gap at open {100 * gap:+5.2f}% '
                     f'| stopped {int(r.reason.str.startswith("STOP").sum())}')
    if {'news', 'current'} <= set(daily.columns):
        both = daily[['news', 'current']].dropna()
        lines.append(f'News picks beat the current watchlist on {int((both.news > both.current).sum())} of {len(both)} days.')
    if {'news', 'SPY'} <= set(daily.columns):
        both = daily[['news', 'SPY']].dropna()
        lines.append(f'News picks beat SPY on {int((both.news > both.SPY).sum())} of {len(both)} days.')
    lines.append('Verdict rule (set before the test): switch only if, after 4 weeks, news picks beat BOTH the current')
    lines.append('watchlist and SPY in total return AND on more than half of the days.')
    return '\n'.join(lines)


def fetch(symbols, start, end, tf):
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    client = StockHistoricalDataClient(os.environ['ALPACA_API_KEY'], os.environ['ALPACA_SECRET_KEY'])
    req = StockBarsRequest(symbol_or_symbols=list(symbols), timeframe=tf, start=start, end=end, feed='iex')
    df = client.get_stock_bars(req).df
    if df.empty:
        return df
    df = df.reset_index()
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True).dt.tz_convert(ET)
    return df


def score_day(d: str, symbols_by_group: dict) -> list:
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    syms = sorted({s for v in symbols_by_group.values() for s in v} | {'SPY'})
    day = pd.Timestamp(d, tz=ET)
    intr = fetch(syms, day, day + timedelta(days=1), TimeFrame(15, TimeFrameUnit.Minute))
    daily = fetch(syms, day - timedelta(days=10), day, TimeFrame.Day)
    out = []
    groups = dict(symbols_by_group, SPY=['SPY'])
    for g, syms_g in groups.items():
        for s in syms_g:
            b = intr[intr['symbol'] == s].set_index('timestamp') if not intr.empty else pd.DataFrame()
            p = daily[(daily['symbol'] == s) & (daily['timestamp'].dt.date < day.date())] if not daily.empty else pd.DataFrame()
            prev = float(p.sort_values('timestamp')['close'].iloc[-1]) if len(p) else None
            r = simulate_day(b, prev) if len(b) else None
            out.append({'date': d, 'group': g, 'symbol': s, **(r or {'reason': 'NO_DATA'})})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    picks = pd.read_csv(PICKS, dtype=str)
    done = pd.read_csv(RESULTS, dtype={'date': str}) if RESULTS.exists() else pd.DataFrame(columns=['date'])
    now = pd.Timestamp.now(tz=ET)
    finished = lambda d: pd.Timestamp(d, tz=ET) + timedelta(hours=16, minutes=15) < now
    todo = [d for d in sorted(picks['date'].unique()) if d not in set(done['date']) and finished(d)]
    rows = []
    for d in todo:
        g = picks[picks['date'] == d].groupby('group')['symbol'].apply(list).to_dict()
        print(f'scoring {d}: {g}')
        rows += score_day(d, g)
    res = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if rows else done
    if rows:
        res.to_csv(RESULTS, index=False)
    scored = res[res['reason'] != 'NO_DATA'] if 'reason' in res else res
    text = summarize(scored)
    SUMMARY.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()

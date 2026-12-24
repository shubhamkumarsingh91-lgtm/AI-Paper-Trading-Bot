#!/usr/bin/env python3
"""
SHADOW-LAB BAR BACKTEST - what happens to trade count and profit when the confidence bar changes?

DISCLAIMER: Independent personal project. Not tied to any employer or agency.
Public market data and simulated money only. No internal or personal data (no SSNs/PHI).
Educational, not investment advice.

HOW IT WORKS
  1. backtest_meta.py (same model, features and exits as live Bot 2) runs walk-forward: every period is
     traded by a model trained only on earlier data. Here it saves every call from 52% confidence up.
  2. Calls are cut down to one check an hour (bars closing at :45), like the Shadow Lab.
  3. The same calls are replayed as a $100k account at each fixed bar, and at the live rule (the bar the
     model picks for itself, and at least 68% while SPY is below its 50-day average).
  Costs are raised from backtest_meta's 0.03% per side to the lab's 0.05%.

Usage: python backtest_shadow_bar.py [--folds 9 --fold-days 41] [--fake]
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import backtest_bear as bb
import backtest_meta as bm

FLOOR = 0.52
BARS = [0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70]
EXTRA_COST = 2 * (0.0005 - 0.0003)


def hourly(T):
    """Keep bars that start at :30, so they close at :45 when the lab checks."""
    return T[T['t'].dt.minute == 30]


def at_bar(T, bar, own_thr):
    """bar = a number, or 'live' = the period's own cutoff and at least 68% on bear days."""
    if bar != 'live':
        return T[T['p'] >= bar]
    thr = T['fold'].map(own_thr)
    need = np.where(T['bear'] == 1, np.maximum(thr, 0.68), thr)
    return T[T['p'] >= need]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=9)
    ap.add_argument('--fold-days', type=int, default=41)
    ap.add_argument('--fake', action='store_true')
    a = ap.parse_args()

    own = {}
    real_train = bm.train_primary

    def train_with_floor(*args, **kw):
        blend, info = real_train(*args, **kw)
        own[len(own) + 1] = float(info['threshold'])
        return blend, dict(info, threshold=FLOOR)
    bm.train_primary = train_with_floor
    bb.no_extra_bear_bar()
    tmp = Path(tempfile.mkdtemp()) / 'raw.json'
    sys.argv = ['backtest_meta.py', '--bot', 'dt100', '--folds', str(a.folds), '--fold-days', str(a.fold_days),
                '--out', str(tmp)] + (['--fake'] if a.fake else [])
    bm.main()

    raw = json.loads(tmp.read_text())
    T = pd.read_csv(tmp.with_name(tmp.stem + '_calls.csv'))
    for c in ('t', 'entry_t', 'exit_t'):
        T[c] = pd.to_datetime(T[c], utc=True).dt.tz_convert('America/New_York')
    T['ret'] -= EXTRA_COST
    T = hourly(T)
    weeks = a.folds * a.fold_days / 7
    spy = raw.get('spy_buy_hold_return')
    print(f'\n=== SHADOW BAR SWEEP {raw.get("test_period")} | hourly checks, 0.05% cost per side | '
          f'SPY buy & hold {spy:+.2%}' if spy is not None else '\n=== SHADOW BAR SWEEP')
    print('live rule cutoffs by period:', own)
    print(f'{"bar":>5s} | {"trades":>6s} {"a week":>6s} {"hit":>6s} {"avg/trade":>9s} {"PF":>5s} {"total":>7s} '
          f'{"maxDD":>7s} | periods in profit | days with a buy')
    n_days = T['t'].dt.date.nunique()
    for bar in ['live'] + BARS:
        sub = at_bar(T, bar, own)
        tr = bm.portfolio(sub)
        s = bm.stats(tr)
        if not s.get('trades'):
            print(f'{bar!s:>5s} | no trades'); continue
        per = [bm.stats(bm.portfolio(sub[sub['fold'] == f])).get('total_pnl', 0.0) for f in own]
        avg = float(np.mean([x['ret'] for x in tr]))
        days = len({pd.Timestamp(x['t']).date() for x in tr})
        print(f'{bar!s:>5s} | {s["trades"]:6d} {s["trades"] / weeks:6.1f} {s["hit_rate"]:6.1%} {avg:+9.3%} '
              f'{s["profit_factor"] or 0:5.2f} {s["total_return"]:+7.2%} {s["max_drawdown"]:7.2%} | '
              f'{sum(x > 0 for x in per)} of {len(per)} | {days} of {n_days}')
    # is confidence informative at all? every hourly call as an independent trade, by confidence band
    print('\nEvery hourly call by confidence band (independent trades):')
    for lo, hi in zip([.52, .54, .56, .58, .60, .62, .64, .66, .68, .70], [.54, .56, .58, .60, .62, .64, .66, .68, .70, 1]):
        g = T[(T['p'] >= lo) & (T['p'] < hi)]
        if len(g):
            print(f'  {lo:.2f}-{hi:.2f}: {len(g):6d} calls, hit {(g["ret"] > 0).mean():5.1%}, avg {g["ret"].mean():+.3%}')


if __name__ == '__main__':
    main()

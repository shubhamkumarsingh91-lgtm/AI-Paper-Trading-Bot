"""
Bot 1 stop / profit-target grid  —  BACKTEST ONLY. The live bots are not touched.

Independent personal project, not tied to any employer or agency.
Public market data and paper money only. No internal or personal data (no SSNs / PHI).
Backtest estimate with stated simplifications; not financial advice.

THE PROBLEM (live paper results, Oct 18 - Dec 11 2026)
  Bot 1 won 3 of 7 trades but its average win was $37 and its average loss $146: two -2% stops
  wiped out everything. Wins are small because most trades are sold at the close after ~1 hour,
  losses are full -2% stops. This grid asks: does a tighter stop and/or a profit target fix the
  lopsided win/loss sizes without killing the hit rate?

THE GRID (everything else exactly as live Bot 1 since Nov 16: carry winners >= +1% overnight with a
breakeven floor, max 3 days, profit locks +1.5% -> breakeven, +4% -> +2%, trail from +6%)
  stop loss       -2% (live)  |  -1.5%  |  -1%
  profit target   none (live) |  +1%  |  +1.5%  |  +2%  |  +3%
  15 combinations; "live" = -2% stop, no target.

HOW THE FILLS ARE MODELLED (Bot 1 has real Alpaca stop orders since Nov 16)
  Stop = a resting stop order: sold at the stop price as soon as a bar's LOW touches it, or at the
  bar's OPEN if it opens below the stop (gap). Target = a resting limit sell: sold at the target
  when a bar's HIGH reaches it (at the open if it opens above). If one bar touches both, the STOP
  is assumed to fill first (pessimistic). Profit locks move the stop up only after a 15-min CLOSE
  shows the gain (the bot checks every 10 minutes). Cost 0.03% per side, as in every backtest.
  One run of backtest_meta.py (same walk-forward AI, label and bear rule as live) with every BUY
  replayed under each combination, then a $100k account per combination (12% per trade, max 5).
  No news / earnings / VIX vetoes; meta filter off. With 15 combinations, the best one will look
  good partly by luck: trust a rule only if it beats live in most test periods and in BOTH halves.

Usage:  python backtest_exits.py --bot b1 --label classic --watchlist AMD,GS,FCX,TSLA,DAL --tag stops
        python backtest_exits.py --bot b1 --fake --folds 2 --fold-days 30     (offline self-test)
"""
import argparse, json, sys, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd

import meta_filter as mf
import backtest_meta as bm

STOPS = [0.02, 0.015, 0.01]                 # 0.02 = live
TARGETS = [None, 0.01, 0.015, 0.02, 0.03]   # None = live (no profit target)
CARRY_MIN = 0.01                            # live since Nov 16
MAX_DAYS = 3
LIVE = 'stop -2.0% | no target'


def combo_name(stop, target):
    return f'stop -{stop:.1%} | ' + ('no target' if target is None else f'target +{target:.1%}')


def make_exit(carry_min=None, max_days=MAX_DAYS, carry_floor=0.0):
    """Same as meta_filter.simulate_exit, plus: at 15:45 keep a trade that is up >= carry_min
    overnight with a stop at entry*(1+carry_floor). carry_min=None = identical to the live exit."""
    R = mf.RULES

    def sim(o, c, mins, days, i_entry, rules=R, max_hold=None):
        entry = o[i_entry]
        peak = entry
        cur, day_ix, carried = days[i_entry], 0, False
        n, j = len(c), i_entry
        while j < n:
            if days[j] != cur:
                if not carried:                          # day ended without a 15:45 bar
                    return c[j - 1], 'EOD', j - 1
                cur, day_ix = days[j], day_ix + 1
                if o[j] <= entry * (1 + carry_floor):    # opened below the overnight stop
                    return o[j], 'GAP_STOP', j
            if mins[j] >= mf.EOD_MINUTE:
                if (carry_min is not None and day_ix < max_days - 1
                        and o[j] / entry - 1 >= carry_min):
                    carried = True
                    k = j
                    while k < n and days[k] == cur:
                        k += 1
                    if k >= n:
                        return o[j], 'EOD', j
                    j = k
                    continue
                return o[j], ('EOD' if day_ix == 0 else 'CARRY_EOD'), j
            if max_hold and j - i_entry >= max_hold:
                return o[j], 'TIME_EXIT', j
            price = c[j]
            peak = max(peak, price)
            pct, peak_pct = price / entry - 1, peak / entry - 1
            if peak_pct >= rules['TRAIL_ACTIVATE_PCT']:
                trail = max(peak * (1 - rules['TRAIL_PCT']), entry * (1 + rules['TRAIL_FLOOR_PCT']))
                if price <= trail:
                    return price, 'TRAILING_STOP', j
            elif peak_pct >= rules['LOCK_PROFIT_AT']:
                if price <= entry * (1 + rules['LOCK_PROFIT_FLOOR']):
                    return price, 'PROFIT_LOCK', j
            elif peak_pct >= rules['LOCK_BREAKEVEN_AT']:
                if price <= entry:
                    return price, 'PROFIT_LOCK', j
            elif carried and pct <= carry_floor:
                return price, 'CARRY_STOP', j
            elif pct <= -rules['STOP_PCT']:
                return price, 'STOP_LOSS', j
            j += 1
        return c[n - 1], 'END_OF_DATA', n - 1
    return sim


def make_exit_intrabar(h, l, stop=0.02, target=None, carry_min=CARRY_MIN, max_days=MAX_DAYS):
    """Live Bot 1 exit with resting stop / target orders filled inside the bar (see the top of the
    file). h, l = the bar highs and lows aligned with o and c. Returns (exit_price, reason, exit_bar)."""
    R = mf.RULES

    def floor_of(entry, peak, carried):
        peak_pct = peak / entry - 1
        if peak_pct >= R['TRAIL_ACTIVATE_PCT']:
            return max(peak * (1 - R['TRAIL_PCT']), entry * (1 + R['TRAIL_FLOOR_PCT'])), 'TRAILING_STOP'
        if peak_pct >= R['LOCK_PROFIT_AT']:
            return entry * (1 + R['LOCK_PROFIT_FLOOR']), 'PROFIT_LOCK'
        if peak_pct >= R['LOCK_BREAKEVEN_AT']:
            return entry, 'PROFIT_LOCK'
        if carried:
            return entry, 'CARRY_STOP'
        return entry * (1 - stop), 'STOP_LOSS'

    def sim(o, c, mins, days, i_entry, rules=R, max_hold=None):
        entry = o[i_entry]
        peak, carried = entry, False
        cur, day_ix = days[i_entry], 0
        tgt = None if target is None else entry * (1 + target)
        n, j = len(c), i_entry
        while j < n:
            if days[j] != cur:
                if not carried:                            # day ended without a 15:45 bar
                    return c[j - 1], 'EOD', j - 1
                cur, day_ix = days[j], day_ix + 1
                fl, _ = floor_of(entry, peak, True)
                if o[j] <= fl:                             # opened below the overnight stop
                    return o[j], 'GAP_STOP', j
            if mins[j] >= mf.EOD_MINUTE:
                if day_ix < max_days - 1 and o[j] / entry - 1 >= carry_min:
                    carried = True
                    k = j
                    while k < n and days[k] == cur:
                        k += 1
                    if k >= n:
                        return o[j], 'EOD', j
                    j = k
                    continue
                return o[j], ('EOD' if day_ix == 0 else 'CARRY_EOD'), j
            if max_hold and j - i_entry >= max_hold:
                return o[j], 'TIME_EXIT', j
            fl, why = floor_of(entry, peak, carried)
            if o[j] <= fl and j > i_entry:                 # bar opened through the stop
                return o[j], why, j
            if l[j] <= fl:
                return fl, why, j
            if tgt is not None and h[j] >= tgt:
                return (o[j] if (o[j] >= tgt and j > i_entry) else tgt), 'TARGET', j
            peak = max(peak, c[j])
            j += 1
        return c[n - 1], 'END_OF_DATA', n - 1
    return sim


def grid_candidates():
    """Replace candidates_for_symbol so every BUY is replayed under every stop x target combination."""
    orig_cands, orig_exit = mf.candidates_for_symbol, mf.simulate_exit

    def patched(sym, df, thr, bear_by_day, bear_min_conf=0.68, max_hold=None):
        mins_all = mf.minutes_of(df.index)
        d = df[(mins_all >= mf.OPEN_MINUTE) & (mins_all < 16 * 60)]     # same rows candidates_for_symbol uses
        h, l = d['high'].to_numpy(float), d['low'].to_numpy(float)
        out = []
        for stop in STOPS:
            for target in TARGETS:
                mf.simulate_exit = make_exit_intrabar(h, l, stop, target)
                try:
                    rows = orig_cands(sym, df, thr, bear_by_day, bear_min_conf, max_hold)
                finally:
                    mf.simulate_exit = orig_exit
                for r in rows:
                    r['combo'] = combo_name(stop, target)
                out += rows
        return out
    mf.candidates_for_symbol = patched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bot', choices=['dt100', 'b1'], default='b1')
    ap.add_argument('--label', choices=['classic', 'classic_day', 'trade'], default='classic')
    ap.add_argument('--folds', type=int, default=9)
    ap.add_argument('--fold-days', type=int, default=41)
    ap.add_argument('--watchlist', default=None, help='Bot 1 only: comma-separated tickers')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--fake', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    if a.watchlist:
        wl = [x.strip().upper() for x in a.watchlist.split(',') if x.strip()]
        bm.bot.FALLBACK_WATCHLIST = list(wl)
        bm.bot.TRAINING_UNIVERSE = list(bm.bot.TRAINING_UNIVERSE) + [x for x in wl if x not in bm.bot.TRAINING_UNIVERSE]

    grid_candidates()
    tmp = Path(tempfile.mkdtemp()) / 'raw.json'
    sys.argv = ['backtest_meta.py', '--bot', a.bot, '--label', a.label, '--folds', str(a.folds),
                '--fold-days', str(a.fold_days), '--out', str(tmp)] + (['--fake'] if a.fake else [])
    bm.main()        # its own printed "RESULT" mixes all combinations: ignore it, the table below is per combination

    raw = json.loads(tmp.read_text())
    T = pd.read_csv(tmp.with_name(tmp.stem + '_calls.csv'))
    for col in ('t', 'entry_t', 'exit_t'):
        T[col] = pd.to_datetime(T[col], utc=True)
    folds = sorted(T['fold'].unique())

    rows = {}
    for combo, C in T.groupby('combo', sort=False):
        C = C.drop(columns=['combo'])
        tr = bm.portfolio(C)
        s = bm.stats(tr)
        rets = np.array([x['ret'] for x in tr]) if tr else np.array([])
        held_days = [pd.Timestamp(x['exit_t']).tz_convert('America/New_York').normalize()
                     != pd.Timestamp(x['entry_t']).tz_convert('America/New_York').normalize() for x in tr]
        rows[combo] = dict(
            account=s, worst_trade_pct=float(rets.min() * 100) if len(rets) else None,
            best_trade_pct=float(rets.max() * 100) if len(rets) else None,
            trades_losing_over_2pct=int((rets < -0.02).sum()), overnight_holds=int(sum(held_days)),
            per_fold_total_pnl=[round(bm.stats(bm.portfolio(C[C['fold'] == f])).get('total_pnl', 0.0), 2) for f in folds])
    live = rows[LIVE]
    half = len(folds) // 2
    for r in rows.values():
        r['periods_beating_live'] = (f"{sum(x > y for x, y in zip(r['per_fold_total_pnl'], live['per_fold_total_pnl']))}"
                                     f" of {len(folds)}")
        r['older_half_pnl'] = round(sum(r['per_fold_total_pnl'][:half]), 2)
        r['newer_half_pnl'] = round(sum(r['per_fold_total_pnl'][half:]), 2)

    report = dict(bot=a.bot, label=a.label, fake_data=a.fake,
                  watchlist=list(bm.bot.FALLBACK_WATCHLIST) if a.bot == 'b1' else 'top-100',
                  traded_symbols=raw['settings']['traded_symbols'], training_symbols=raw['settings']['training_symbols'],
                  test_period=raw.get('test_period'), spy_buy_hold_return=raw.get('spy_buy_hold_return'),
                  primary_cutoffs=[f['primary']['threshold'] for f in raw['folds']],
                  results=rows, runtime_sec=round(time.time() - t0),
                  disclaimer='Independent personal project, not tied to any employer or agency. Public market data '
                             'and paper money only. Backtest estimate with stated simplifications; not financial advice.')
    out = Path(f'state/backtest_exits_{a.bot}{"_" + a.tag if a.tag else ""}{"_fake" if a.fake else ""}.json')
    out.write_text(json.dumps(report, indent=2, default=str))

    spy = report['spy_buy_hold_return']
    print(f'\n=== STOP / TARGET GRID {a.bot} label={a.label} {report["test_period"]}'
          + (f' (SPY buy & hold {spy:+.2%})' if spy is not None else '')
          + f' | stocks {",".join(report["watchlist"]) if a.bot == "b1" else "top-100"}'
          + f' | traded {report["traded_symbols"]}, trained on {report["training_symbols"]}')
    print(f'{"stop | target":32s} | {"trades":>6s} {"hit":>6s} {"$/trade":>8s} {"PF":>5s} {"total":>7s} '
          f'{"maxDD":>7s} | {"worst":>6s} {"best":>6s} {">2% loss":>8s} {"overnight":>9s} | beats live | $ older half / newer half')
    for combo, r in rows.items():
        s = r['account']
        if not s.get('trades'):
            print(f'{combo:32s} | no trades'); continue
        pf = '-' if s['profit_factor'] is None else f'{s["profit_factor"]:.2f}'
        print(f'{combo:32s} | {s["trades"]:6d} {s["hit_rate"]:6.1%} {s["profit_per_trade"]:8.2f} {pf:>5s} '
              f'{s["total_return"]:+7.2%} {s["max_drawdown"]:7.2%} | {r["worst_trade_pct"]:5.2f}% {r["best_trade_pct"]:5.2f}% '
              f'{r["trades_losing_over_2pct"]:8d} {r["overnight_holds"]:9d} | {r["periods_beating_live"]:>10s} | '
              f'{r["older_half_pnl"]:+.0f} / {r["newer_half_pnl"]:+.0f}')
        print(f'{"":32s}   avg win ${s["avg_win"]:.0f} / avg loss ${s["avg_loss"]:.0f} | exits {s["exits"]}')
    print(f'Saved {out} ({report["runtime_sec"]}s)')


if __name__ == '__main__':
    main()

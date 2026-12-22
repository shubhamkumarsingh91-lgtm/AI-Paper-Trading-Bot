"""
"Ride winners" exits on Bot 2 (Day-Trade-100), 2 years  -  BACKTEST ONLY. Live bots are not touched.

Independent personal project, not tied to any employer or agency.
Public market data and paper money only. No internal or personal data (no SSNs / PHI).
Backtest estimate with stated simplifications; not financial advice.

THE QUESTION
  The Shadow Lab test "bot0-ride-winners" changes only how Bot 2 SELLS. It may need months to reach
  30 trades. Would those exits have beaten Bot 2's own exits over the last 2 years?

THE EXITS (same rules and constants as shadow_lab/bot0_exits.py)
  live          Bot 2 today: -2% stop, profit locks, everything sold at 15:45
  dip only      + CANDLE DIP: sell after 2 red 15-minute candles, the last closing below the 9-candle EMA
  carry only    + CARRY: at 15:45 keep a trade that is up >= +1% and above its EMA 9 (max 2 nights);
                  next days sell it at the buy price or lower, or if the first candle of the day
                  closes below that day's open
  ride winners  both together = Bot 0
  Each is also run with "no bear buys" (skip every buy while SPY is below its 50-day average).

HOW
  backtest_meta.py's walk-forward AI (18 periods of 41 days; each model only sees earlier dates) finds
  the BUY calls once. Every call is replayed under each exit, then each exit gets its own $100k account
  with the live rules (5 open, one buy per bar, 12% size, 6% in a bear market, 0.03% cost per side).
  To finish faster, the 18 periods are split into 3 chunks that run at the same time; --combine then
  joins their calls and runs one continuous account.

SIMPLIFICATIONS
  - rules are checked at every 15-minute close (the Shadow Lab checks hourly, live Bot 2 every 10 min)
  - EMA 9 uses regular-hours candles only
  - no news, earnings or VIX vetoes; the meta filter is off, as on live Bot 2
  - 8 versions are compared, so the best one is partly luck: look for a clear, steady lead

Usage:
  python backtest_ride_winners.py --chunk 1 --chunks 3 --out-dir ride_parts      (also 2 and 3)
  python backtest_ride_winners.py --combine ride_parts
  python backtest_ride_winners.py --chunk 1 --chunks 1 --folds 2 --fake --out-dir /tmp/x   (offline self-test)
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

import meta_filter as mf
import backtest_meta as bm
from shadow_lab import bot0_exits as b0

FOLDS, FOLD_DAYS = 18, 41
END = '2026-12-19'                 # exclusive: the last tested day is Friday Dec 18 2026
EXITS = {'live': (False, False), 'dip only': (True, False),
         'carry only': (False, True), 'ride winners': (True, True)}          # name -> (dip, carry)


# ── the exits ─────────────────────────────────────────────────────────────
def make_exit(dip, carry):
    """Replay one trade like meta_filter.simulate_exit, plus Bot 0's rules when switched on."""
    memo = {}

    def ema_of(c):                                   # one EMA per price series, not one per trade
        if memo.get('c') is not c:
            memo['c'], memo['ema'] = c, pd.Series(c).ewm(span=b0.EMA_SPAN, adjust=False).mean().to_numpy()
        return memo['ema']

    def sim(o, c, mins, days, i_entry, rules=mf.RULES, max_hold=None):
        e = ema_of(c)
        entry = peak = o[i_entry]
        cur, nights, carried = days[i_entry], 0, False
        n, j = len(c), i_entry
        while j < n:
            first_bar = False
            if days[j] != cur:
                if not carried:                      # day ended without a 15:45 bar (half day / gap)
                    return c[j - 1], 'EOD', j - 1
                cur, carried, first_bar = days[j], False, True
            if mins[j] >= mf.EOD_MINUTE:
                keep = carry and b0.should_carry(o[j] / entry - 1, o[j], e[j - 1], nights)
                k = j
                while k < n and days[k] == cur:
                    k += 1
                if not keep or k >= n:               # sold, or the data ends before another day
                    return o[j], 'EOD' if nights == 0 else 'CARRY_EOD', j
                nights, carried, j = nights + 1, True, k
                continue
            price = c[j]
            if nights:                               # held overnight: Bot 0's floor and morning dip first
                if b0.carry_floor(price, entry):
                    return price, 'CARRY_FLOOR', j
                if first_bar and price < o[j]:
                    return price, 'MORNING_DIP', j
            if dip and j - i_entry >= b0.DIP_RED_CANDLES - 1:
                k = range(j - b0.DIP_RED_CANDLES + 1, j + 1)
                if all(c[x] < o[x] for x in k) and price < e[j]:
                    return price, 'CANDLE_DIP', j
            peak = max(peak, price)
            pct, peak_pct = price / entry - 1, peak / entry - 1
            if peak_pct >= rules['TRAIL_ACTIVATE_PCT']:
                if price <= max(peak * (1 - rules['TRAIL_PCT']), entry * (1 + rules['TRAIL_FLOOR_PCT'])):
                    return price, 'TRAILING_STOP', j
            elif peak_pct >= rules['LOCK_PROFIT_AT']:
                if price <= entry * (1 + rules['LOCK_PROFIT_FLOOR']):
                    return price, 'PROFIT_LOCK', j
            elif peak_pct >= rules['LOCK_BREAKEVEN_AT']:
                if price <= entry:
                    return price, 'PROFIT_LOCK', j
            elif pct <= -rules['STOP_PCT']:
                return price, 'STOP_LOSS', j
            j += 1
        return c[n - 1], 'END_OF_DATA', n - 1
    return sim


def replay_under_every_exit():
    """Make backtest_meta replay each BUY call once per exit (extra column 'combo')."""
    orig_cands, orig_exit = mf.candidates_for_symbol, mf.simulate_exit

    def patched(*args, **kw):
        out = []
        for name, (dip, carry) in EXITS.items():
            mf.simulate_exit = make_exit(dip, carry)
            try:
                rows = orig_cands(*args, **kw)
            finally:
                mf.simulate_exit = orig_exit
            for r in rows:
                r['combo'] = name
            out += rows
        return out
    mf.candidates_for_symbol = patched


# ── one chunk of periods ──────────────────────────────────────────────────
def run_chunk(a):
    folds = a.folds // a.chunks
    later = (a.chunks - a.chunk) * folds             # periods that belong to later chunks
    end = pd.Timestamp(END, tz='America/New_York') - pd.Timedelta(days=later * FOLD_DAYS)
    if not a.fake:
        real, skip = bm.bot.fetch_bars, (pd.Timestamp.now(tz='America/New_York') - end).days + 1

        def fetch_until_end(sym, days=None, **kw):
            df = real(sym, days=days + skip, **kw)
            return df[df.index < end]
        bm.bot.fetch_bars = fetch_until_end
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    raw = out / f'part{a.chunk}.json'

    # SPY for buy & hold, saved so --combine can compare over the whole period
    replay_under_every_exit()
    sys.argv = ['backtest_meta.py', '--bot', a.bot, '--folds', str(folds), '--fold-days', str(FOLD_DAYS),
                '--out', str(raw)] + (['--fake'] if a.fake else [])
    bm.main()              # its printed "RESULT" mixes every exit together: ignore it, use --combine
    span = folds * FOLD_DAYS + 5
    spy = bm.fake_bars('SPY', span) if a.fake else bm.bot.fetch_bars('SPY', days=span)
    spy[['open', 'close']].to_csv(out / f'part{a.chunk}_spy.csv')


# ── join the chunks and score every version ───────────────────────────────
def score(C, fold_ids):
    trades = bm.portfolio(C)
    s = bm.stats(trades)
    ret = np.array([t['ret'] for t in trades])
    size = np.array([t['size'] for t in trades])
    # same trades and sizes at the Shadow Lab's higher cost (0.05% a side)
    r05 = np.array([mf.net_return(t['entry'], t['exit'], 0.0005) for t in trades])
    et = lambda x: pd.Timestamp(x).tz_convert('America/New_York').normalize()
    s.update(total_return_at_005_cost=float((size * r05).sum() / 100_000) if len(trades) else None,
             avg_ret_per_trade=float(ret.mean()) if len(ret) else None,
             worst_trade=float(ret.min()) if len(ret) else None,
             best_trade=float(ret.max()) if len(ret) else None,
             overnight_holds=sum(et(t['exit_t']) != et(t['entry_t']) for t in trades),
             per_period_pnl=[round(bm.stats(bm.portfolio(C[C['fold'] == f])).get('total_pnl', 0.0), 2)
                             for f in fold_ids])
    return s, trades


def combine(a):
    parts = sorted(Path(a.combine).glob('part*.json'))
    calls, tests, spy, done, skipped = [], [], [], 0, []
    for p in parts:
        rep = json.loads(p.read_text())
        T = pd.read_csv(p.with_name(p.stem + '_calls.csv'))
        T['fold'] += done
        calls.append(T)
        tests += [f['test'] for f in rep['folds']]
        done += len(rep['folds'])
        skipped.append((rep['settings']['traded_symbols'], rep['settings']['training_symbols']))
        q = pd.read_csv(p.with_name(p.stem + '_spy.csv'), index_col=0)
        q.index = pd.to_datetime(q.index, utc=True).tz_convert('America/New_York')
        spy.append(q)
    if len({s for s in skipped}) != 1:
        raise SystemExit(f'chunks used different stock counts: {skipped}')
    for (_, end), (start, _) in zip(tests, tests[1:]):
        if end != start:
            raise SystemExit(f'periods do not join up: one ends {end}, the next starts {start}')
    T = pd.concat(calls, ignore_index=True)
    for col in ('t', 'entry_t', 'exit_t'):
        T[col] = pd.to_datetime(T[col], utc=True).dt.tz_convert('America/New_York')
    fold_ids = list(range(1, done + 1))
    S = pd.concat(spy); S = S[~S.index.duplicated()].sort_index()
    S = S[S.index >= pd.Timestamp(tests[0][0], tz='America/New_York')]
    daily = S['close'].resample('1D').last().dropna()
    spy_ret, spy_dd = float(S['close'].iloc[-1] / S['open'].iloc[0] - 1), float((daily / daily.cummax() - 1).min())

    rows, all_trades = {}, []
    for name in EXITS:
        C = T[T['combo'] == name].drop(columns='combo')
        for label, X in ((name, C), (f'{name}, no bear buys', C[C['bear'] == 0])):
            rows[label], tr = score(X, fold_ids)
            all_trades.append(pd.DataFrame(tr).assign(version=label))
    live = rows['live']['per_period_pnl']
    half = done // 2
    for r in rows.values():
        diff = np.array(r['per_period_pnl']) - np.array(live)
        r['periods_beating_live'] = f'{int((diff > 0).sum())} of {done}'
        r['older_half_vs_live'], r['newer_half_vs_live'] = float(diff[:half].sum()), float(diff[half:].sum())

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        test_period=[tests[0][0], tests[-1][1]], periods=tests, spy_buy_hold_return=spy_ret, spy_max_drawdown=spy_dd,
        stocks_traded=skipped[0][0], stocks_trained_on=skipped[0][1], buy_calls=int((T['combo'] == 'live').sum()),
        results=rows, disclaimer='Independent personal project, not tied to any employer or agency. Public market data '
        'and paper money only. Backtest estimate with stated simplifications; not financial advice.'), indent=1))
    pd.concat(all_trades).to_csv(out.with_name(out.stem + '_trades.csv'), index=False)

    print(f'=== RIDE WINNERS on Bot 2, {tests[0][0]} to {tests[-1][1]} | {done} periods | '
          f'{skipped[0][0]} stocks | {int((T["combo"] == "live").sum())} buy calls | '
          f'SPY buy & hold {spy_ret:+.2%}, worst drop {spy_dd:.2%}')
    print(f'{"version":28s} | trades   hit  $/trade    PF    total  at .05%   maxDD | overnight  worst   best | '
          f'beats live | $ vs live: older half, newer half')
    for name, s in rows.items():
        if not s.get('trades'):
            print(f'{name:28s} | no trades'); continue
        pf = s['profit_factor']
        print(f'{name:28s} | {s["trades"]:6d} {s["hit_rate"]:5.1%} {s["profit_per_trade"]:8.2f} '
              f'{"-" if pf is None else f"{pf:.2f}":>5s} {s["total_return"]:+8.2%} {s["total_return_at_005_cost"]:+8.2%} '
              f'{s["max_drawdown"]:7.2%} | {s["overnight_holds"]:9d} {s["worst_trade"]:6.1%} {s["best_trade"]:6.1%} | '
              f'{s["periods_beating_live"]:>10s} | {s["older_half_vs_live"]:+9.0f} {s["newer_half_vs_live"]:+9.0f}')
        print(f'{"":28s}   exits {s["exits"]}')
    print('Independent personal project, not tied to any employer or agency. Public market data and paper money only. '
          'Not financial advice.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bot', choices=['dt100', 'b1'], default='dt100')
    ap.add_argument('--chunk', type=int)
    ap.add_argument('--chunks', type=int, default=3)
    ap.add_argument('--folds', type=int, default=FOLDS)
    ap.add_argument('--out-dir', default='ride_parts')
    ap.add_argument('--combine', default=None, help='folder with the chunk files')
    ap.add_argument('--out', default='state/backtest_ride_winners_dt100.json')
    ap.add_argument('--fake', action='store_true', help='offline self-test on random data')
    a = ap.parse_args()
    t0 = time.time()
    combine(a) if a.combine else run_chunk(a)
    print(f'({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

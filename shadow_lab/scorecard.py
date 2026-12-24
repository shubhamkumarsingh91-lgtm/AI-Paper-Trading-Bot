#!/usr/bin/env python3
"""
SHADOW LAB - one scorecard for all three live bots and every shadow test.

DISCLAIMER: Independent personal project. Not tied to any employer or agency.
Public market data and simulated money only. No internal or personal data (no SSNs/PHI).
Educational, not investment advice.

READS (never writes) the live bots' files:
  Bot 1        state/trade_log.json, state/scorecard.csv
  Bot 2        state_dt100/trade_log.json, state_dt100/scorecard.csv
  Regime bot   state/regime_scorecard.csv
and each shadow test's shadow_lab/runs/<name>/broker.json + equity.csv.

WRITES shadow_lab/SCORECARD.md (readable on GitHub) and shadow_lab/scorecard.json.

TRADING COSTS
  Live paper fills are perfect, so the live bots' P&L is shown twice: as Alpaca reports it, and
  after an estimated cost of cost_bps_per_side on each buy and each sell (default 0.05% a side).
  Shadow tests already pay that cost inside the simulated broker, so their P&L is after costs.

REAL-MONEY CHECKLIST (all four must be true, for a version that has not been changed meanwhile)
  1. at least 100 closed trades
  2. profitable after trading costs
  3. average win at least 1.2 x average loss (after costs)
  4. ahead of SPY over the same days
"""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / 'shadow_lab'

MIN_TRADES_REAL_MONEY = 100
MIN_WIN_LOSS_RATIO = 1.2


# ── helpers ──────────────────────────────────────────────────────────
def read_csv(path):
    p = Path(path)
    return list(csv.DictReader(open(p))) if p.exists() else []


def read_json(path, default):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def trade_stats(trades, cost_side=0.0):
    """trades: list of {pnl, pct, notional}. cost_side: extra cost per side to subtract
    (0 when the P&L already includes costs). Returns the numbers the scorecard shows."""
    n = len(trades)
    out = {'trades': n}
    if n == 0:
        return out
    adj = []
    for t in trades:
        cost = 2 * cost_side * t['notional']
        adj.append({'pnl': t['pnl'] - cost, 'pct': t['pct'] - 2 * cost_side})
    wins = [t for t in adj if t['pnl'] > 0]
    losses = [t for t in adj if t['pnl'] <= 0]
    gross_win = sum(t['pnl'] for t in wins)
    gross_loss = -sum(t['pnl'] for t in losses)
    avg_win = sum(t['pct'] for t in wins) / len(wins) if wins else 0.0
    avg_loss = -sum(t['pct'] for t in losses) / len(losses) if losses else 0.0
    out.update({
        'pnl_reported': round(sum(t['pnl'] for t in trades), 2),
        'est_costs': round(sum(2 * cost_side * t['notional'] for t in trades), 2),
        'pnl_after_costs': round(sum(t['pnl'] for t in adj), 2),
        'wins': len(wins), 'losses': len(losses),
        'win_rate': round(len(wins) / n, 4),
        'avg_win_pct': round(avg_win, 5),
        'avg_loss_pct': round(avg_loss, 5),
        'win_loss_ratio': round(avg_win / avg_loss, 3) if avg_loss else None,
        'profit_factor': round(gross_win / gross_loss, 3) if gross_loss else None,
        'avg_pnl_per_trade': round(sum(t['pnl'] for t in adj) / n, 2),
        'avg_pct_per_trade': round(sum(t['pct'] for t in adj) / n, 5),
    })
    return out


def checklist(stats, vs_spy):
    """The four real-money tests. Returns list of (label, passed)."""
    n = stats.get('trades', 0)
    ratio = stats.get('win_loss_ratio')
    return [
        (f'{MIN_TRADES_REAL_MONEY}+ closed trades ({n} so far)', n >= MIN_TRADES_REAL_MONEY),
        ('Profitable after trading costs', stats.get('pnl_after_costs', 0) > 0),
        (f'Average win at least {MIN_WIN_LOSS_RATIO}x average loss', ratio is not None and ratio >= MIN_WIN_LOSS_RATIO),
        ('Ahead of SPY over the same days', vs_spy is not None and vs_spy > 0),
    ]


def live_trades(log_path):
    """Closed trades from a live bot's trade_log.json (SELL rows)."""
    out = []
    for t in read_json(log_path, []):
        if t.get('action') != 'SELL' or 'pnl' not in t:
            continue
        entry = float(t.get('entry_price') or 0)
        qty = abs(float(t.get('qty') or 0))
        out.append({'pnl': float(t['pnl']), 'pct': float(t.get('pct') or 0), 'notional': entry * qty,
                    'date': str(t.get('timestamp', ''))[:10]})
    return out


def score_return(rows, ret_key='bot_return', spy_key='spy_return'):
    """Since-start return of a bot and SPY from a scorecard.csv (both since that file's first row)."""
    if not rows:
        return None, None, None, None
    last = rows[-1]
    return float(last[ret_key]), float(last[spy_key]), rows[0]['date'], last['date']


# ── live bots ────────────────────────────────────────────────────────
def live_bot(name, folder, cost_side, what):
    trades = live_trades(ROOT / folder / 'trade_log.json')
    stats = trade_stats(trades, cost_side)
    bot_ret, spy_ret, start, end = score_return(read_csv(ROOT / folder / 'scorecard.csv'))
    vs = None if bot_ret is None else round(bot_ret - spy_ret, 4)
    return {'name': name, 'what': what, 'kind': 'live', 'stats': stats,
            'bot_return': bot_ret, 'spy_return': spy_ret, 'vs_spy': vs, 'start': start, 'end': end,
            'last_trade': max((t['date'] for t in trades), default=None),
            'checklist': checklist(stats, vs)}


def regime_bot():
    rows = read_csv(ROOT / 'state' / 'regime_scorecard.csv')
    bot_ret, spy_ret, start, end = score_return(rows)
    # Days in sideways mode: a day's result comes from what was bought at the previous day's 3:45 pm
    # run, so each day is credited to the previous row's regime.
    side_bot = side_spy = 1.0
    side_days = 0
    for prev, cur in zip(rows, rows[1:]):
        b = (1 + float(cur['bot_return'])) / (1 + float(prev['bot_return']))
        s = (1 + float(cur['spy_return'])) / (1 + float(prev['spy_return']))
        if prev['regime'] == 'SIDEWAYS':
            side_bot *= b
            side_spy *= s
            side_days += 1
    vs = None if bot_ret is None else round(bot_ret - spy_ret, 4)
    return {'name': 'Regime bot', 'kind': 'regime',
            'what': 'Holds SPY in bull and bear markets; 10 oversold stocks when sideways.',
            'bot_return': bot_ret, 'spy_return': spy_ret, 'vs_spy': vs, 'start': start, 'end': end,
            'regime_now': rows[-1]['regime'] if rows else None,
            'sideways_days': side_days,
            'sideways_bot_return': round(side_bot - 1, 4) if side_days else None,
            'sideways_spy_return': round(side_spy - 1, 4) if side_days else None}


# ── shadow tests ─────────────────────────────────────────────────────
def shadow_test(cand, min_trades):
    run = LAB / 'runs' / cand['name']
    broker = read_json(run / 'broker.json', None)
    closed = broker['closed'] if broker else []
    trades = [{'pnl': c['pnl'], 'pct': c['pct'], 'notional': c['notional'], 'date': (c.get('closed') or '')[:10]}
              for c in closed]
    stats = trade_stats(trades, 0.0)                    # costs already paid in the simulator
    eq = read_csv(run / 'equity.csv')
    bot_ret = spy_ret = vs = None
    start = end = None
    if broker and eq:
        start_cash = float(broker['start_cash'])
        bot_ret = round(float(eq[-1]['equity']) / start_cash - 1, 4)
        spy_ret = round(float(eq[-1]['spy_close']) / float(eq[0]['spy_close']) - 1, 4) if len(eq) > 1 else 0.0
        vs = round(bot_ret - spy_ret, 4)
        start, end = eq[0]['date'], eq[-1]['date']
    return {'name': cand['name'], 'kind': 'shadow', 'active': cand.get('active', True),
            'what': cand.get('what', ''), 'why': cand.get('why', ''), 'started': cand.get('started'),
            'stats': stats, 'bot_return': bot_ret, 'spy_return': spy_ret, 'vs_spy': vs,
            'start': start, 'end': end, 'min_trades': min_trades,
            'open_positions': sorted((broker or {}).get('positions', {}).keys())}


def verdict(test, control, min_trades):
    """Shadow test vs the control copy of Bot 2, on average result per trade after costs."""
    if test['name'] == control['name']:
        return 'Yardstick'
    n, c = test['stats'].get('trades', 0), control['stats'].get('trades', 0)
    if n < min_trades or c < min_trades:
        return f'Collecting data ({n}/{min_trades} trades; control {c}/{min_trades})'
    a, b = test['stats']['avg_pct_per_trade'], control['stats']['avg_pct_per_trade']
    if a > b and test['stats'].get('pnl_after_costs', 0) > 0:
        return 'Ahead of the control copy - candidate to move to a live bot'
    if a > b:
        return 'Ahead of the control copy, but still losing money after costs'
    return 'Behind the control copy - drop the idea'


# ── report ───────────────────────────────────────────────────────────
def pct(x, digits=1):
    return '-' if x is None else f'{x * 100:+.{digits}f}%'


def money(x):
    return '-' if x is None else f'${x:+,.2f}'


def stats_row(label, s, extra=''):
    if not s.get('trades'):
        return f'| {label} | 0 | - | - | - | - | - | - | {extra} |'
    ratio = '-' if s['win_loss_ratio'] is None or not s['wins'] else f"{s['win_loss_ratio']:.2f}"
    avg_win = pct(s['avg_win_pct'], 2) if s['wins'] else '-'
    avg_loss = f"-{s['avg_loss_pct'] * 100:.2f}%" if s['losses'] else '-'
    return (f"| {label} | {s['trades']} | {s['win_rate'] * 100:.0f}% | {avg_win} | "
            f"{avg_loss} | {ratio} | {money(s['pnl_reported'])} | "
            f"{money(s['pnl_after_costs'])} | {extra} |")


def build(now=None):
    cfg = json.loads((LAB / 'candidates.json').read_text())
    cost_side = float(cfg.get('cost_bps_per_side', 5)) / 10_000
    min_trades = int(cfg.get('min_trades_for_verdict', 30))
    now = now or datetime.now(timezone.utc)

    b1 = live_bot('Bot 1', 'state', cost_side, 'AI day trader, 5-stock watchlist (with overnight-winner exits).')
    b2 = live_bot('Bot 2 (Day-Trade-100)', 'state_dt100', cost_side, 'AI day trader, 100 most-traded S&P 500 stocks.')
    rg = regime_bot()
    tests = [shadow_test(c, min_trades) for c in cfg['candidates']]
    # The yardstick is the test the others are judged against; the simulator check always uses the copy
    # that still has live Bot 2's own bar (Dec 24 2026: they became two different tests).
    first = next((t for t in tests if t['name'].startswith('control')), tests[0] if tests else None)
    control = next((t for t in tests if t['name'] == cfg.get('yardstick')), first)
    live_copy = next((t for t in tests if t['name'] == 'control-bot2-copy'), None)
    for t in tests:
        t['verdict'] = verdict(t, control, min_trades) if control else '-'
        if t is live_copy and t is not control:
            t['verdict'] = 'Simulator check only'

    L = []
    L.append('# Shadow Lab scorecard')
    L.append('')
    L.append('> **Disclaimer:** Independent personal project, not tied to any employer or agency. '
             'Paper and simulated money only, public market data only, no internal or personal data '
             '(no SSNs/PHI). Educational, not investment advice.')
    L.append('')
    L.append(f'Updated {now:%Y-%m-%d %H:%M} UTC. Rebuilt automatically after every shadow run. '
             f'Trading cost assumed: {cost_side * 100:.2f}% per buy and per sell '
             f'({2 * cost_side * 100:.2f}% per round trip).')
    L.append('')
    L.append('## 1. Live bots (Alpaca paper accounts)')
    L.append('')
    L.append('| Bot | Return | SPY, same days | vs SPY | Since | Last trade |')
    L.append('|---|---|---|---|---|---|')
    for b in (b1, b2):
        L.append(f"| {b['name']} | {pct(b['bot_return'])} | {pct(b['spy_return'])} | {pct(b['vs_spy'])} | "
                 f"{b['start'] or '-'} | {b['last_trade'] or '-'} |")
    L.append(f"| {rg['name']} | {pct(rg['bot_return'])} | {pct(rg['spy_return'])} | {pct(rg['vs_spy'])} | "
             f"{rg['start'] or '-'} | regime now: {rg['regime_now'] or '-'} |")
    L.append('')
    L.append('| Bot | Trades | Win rate | Avg win | Avg loss | Win/loss | P&L (Alpaca) | P&L after est. costs | |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    L.append(stats_row(b1['name'], b1['stats']))
    L.append(stats_row(b2['name'], b2['stats']))
    L.append('')
    if rg['sideways_days']:
        L.append(f"**Regime bot, sideways days only** ({rg['sideways_days']} days holding the stock basket): "
                 f"basket {pct(rg['sideways_bot_return'])} vs SPY {pct(rg['sideways_spy_return'])}. "
                 'This is the only part of the regime bot that differs from holding SPY.')
        L.append('')
    L.append('### Ready for real money?')
    L.append('')
    for b in (b1, b2):
        passed = sum(ok for _, ok in b['checklist'])
        L.append(f"**{b['name']}: {passed} of 4**")
        for label, ok in b['checklist']:
            L.append(f"- {'✅' if ok else '❌'} {label}")
        L.append('')
    L.append('## 2. Shadow tests (simulated broker, costs included)')
    L.append('')
    L.append('Each test is the real Bot 2 engine with the same trained model as live Bot 2, on the same market '
             f"days, with one rule changed compared with the yardstick, {control['name'] if control else '-'}. "
             f'A test is judged against it after {min_trades}+ trades each.')
    L.append('')
    yard_bar = next((c.get('confidence_bar') for c in cfg['candidates'] if control and c['name'] == control['name']), None)
    if yard_bar:
        L.append(f'Confidence bar for the low-bar tests right now: **{yard_bar:.0%}** (changes are in `bar_history.csv`).')
        L.append('')
    L.append('| Test | Trades | Win rate | Avg win | Avg loss | Win/loss | P&L | P&L after costs | Verdict |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for t in tests:
        label = t['name'] + ('' if t['active'] else ' (paused)')
        # the simulator's P&L already includes costs, so both P&L columns match
        L.append(stats_row(label, t['stats'], t['verdict']))
    L.append('')
    L.append('| Test | Return | SPY, same days | vs SPY | Since | Open now |')
    L.append('|---|---|---|---|---|---|')
    for t in tests:
        L.append(f"| {t['name']} | {pct(t['bot_return'])} | {pct(t['spy_return'])} | {pct(t['vs_spy'])} | "
                 f"{t['start'] or t['started'] or '-'} | {', '.join(t['open_positions']) or '-'} |")
    L.append('')
    if live_copy:
        cs = live_copy['stats']
        since = live_copy['started'] or ''
        live_same = [t for t in live_trades(ROOT / 'state_dt100' / 'trade_log.json') if t['date'] >= since]
        ls = trade_stats(live_same, cost_side)
        L.append('### Simulator check')
        L.append('')
        L.append(f"Since {since}, live Bot 2 closed {ls.get('trades', 0)} trades "
                 f"({money(ls.get('pnl_after_costs'))} after estimated costs); the control copy closed "
                 f"{cs.get('trades', 0)} ({money(cs.get('pnl_after_costs'))}). They will not match exactly: "
                 'the lab checks once an hour while live Bot 2 checks every 10 minutes, and it fills at the latest '
                 '15-minute bar price. So the control copy will trade less often than live Bot 2. '
                 'A large gap means the simulator needs fixing before its verdicts can be trusted.')
        L.append('')
    L.append('## 3. What each test is checking')
    L.append('')
    for t in tests:
        L.append(f"- **{t['name']}**: {t['what']} {t['why']}")
    L.append('')
    L.append('## How a change goes live')
    L.append('')
    L.append('1. Backtest the idea on past data (as before).')
    L.append('2. If it passes, add it as a test in `shadow_lab/candidates.json`. The live bots are not touched.')
    L.append(f'3. Let it run forward next to the yardstick until both have {min_trades}+ trades.')
    L.append('4. Only a test that beats the yardstick after costs moves to a live bot. That live bot\'s '
             'scorecard then restarts, and nothing else changes on it for the next test period.')
    L.append('')

    (LAB / 'SCORECARD.md').write_text('\n'.join(L))
    out = {'updated': now.isoformat(timespec='seconds'), 'cost_bps_per_side': cost_side * 10_000,
           'live': [b1, b2, rg], 'shadow': tests}
    (LAB / 'scorecard.json').write_text(json.dumps(out, indent=1, default=str))
    return out


if __name__ == '__main__':
    o = build()
    print((LAB / 'SCORECARD.md').read_text())

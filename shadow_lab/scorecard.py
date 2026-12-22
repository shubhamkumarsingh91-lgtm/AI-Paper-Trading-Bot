#!/usr/bin/env python3
"""
SHADOW LAB - one scorecard for all three live bots and every shadow test.

DISCLAIMER: Independent personal project. Not tied to any employer or agency.
Public market data and simulated money only. No internal or personal data (no SSNs/PHI).
Educational, not investment advice.

READS (never writes) the live bots' files:
  Bot 1        state/trade_log.json, broker_orders.json, scorecard.csv
  Bot 2        state_dt100/trade_log.json, broker_orders.json, scorecard.csv
  Regime bot   state/regime_scorecard.csv
and each shadow test's shadow_lab/runs/<name>/broker.json + equity.csv.

WRITES shadow_lab/SCORECARD.md (readable on GitHub) and shadow_lab/scorecard.json.

REAL FILL PRICES (Dec 22 2026)
  A bot writes its trade log when it decides to sell, using the last price it saw. The order then
  fills seconds later at a slightly different price. broker_orders.json holds the prices Alpaca
  really filled at, so each logged sell is matched to its fill (same stock, same quantity, nearest
  time) and the P&L is worked out from that. If a fill is not in the file yet (the bots refresh it
  before the open and at the end of the day), the logged estimate is used and counted as such.

TRADING COSTS
  Alpaca paper charges no trading costs, so the live bots' P&L is shown twice: at real fill prices, and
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
from datetime import datetime, timedelta, timezone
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


def utc(ts):
    """ISO time -> aware UTC datetime (the bots' logs carry no time zone; GitHub's runners use UTC)."""
    t = datetime.fromisoformat(str(ts).replace('Z', '+00:00'))
    return t.astimezone(timezone.utc) if t.tzinfo else t.replace(tzinfo=timezone.utc)


# How far a fill may be from its log line. A market order fills seconds after it is logged. A resting
# stop order can fill well before the bot notices it (at worst over a long weekend).
FILL_AFTER_LOG = timedelta(minutes=30)
FILL_BEFORE_LOG = timedelta(days=4)


def match_fills(sells, orders):
    """For each logged sell, the price Alpaca filled it at, or None. Each fill is used only once."""
    fills = [{'symbol': o['symbol'], 'qty': float(o['qty']), 'price': float(o['price']), 'at': utc(o['filled_at'])}
             for o in orders if o.get('side') == 'sell' and float(o.get('price') or 0) > 0]
    pairs = []
    for i, t in enumerate(sells):
        logged = utc(t['timestamp'])
        for j, f in enumerate(fills):
            if f['symbol'] != t['symbol'] or abs(f['qty'] - abs(float(t['qty']))) > 1e-6:
                continue
            gap = f['at'] - logged
            if -FILL_BEFORE_LOG <= gap <= FILL_AFTER_LOG:
                pairs.append((abs(gap.total_seconds()), i, j))
    price, used = {}, set()
    for _, i, j in sorted(pairs):                       # closest pairs first
        if i not in price and j not in used:
            price[i] = fills[j]['price']
            used.add(j)
    return [price.get(i) for i in range(len(sells))]


def live_trades(log_path, broker_path=None):
    """Closed trades from a live bot's trade_log.json (SELL rows), at Alpaca's real fill prices where
    broker_path (broker_orders.json) has them. 'logged_pnl' keeps the bot's own estimate."""
    sells = [t for t in read_json(log_path, []) if t.get('action') == 'SELL' and 'pnl' in t]
    orders = read_json(broker_path, {}).get('orders', []) if broker_path else []
    out = []
    for t, fill in zip(sells, match_fills(sells, orders)):
        entry = float(t.get('entry_price') or 0)        # Alpaca's average buy price: already a real fill
        qty = abs(float(t.get('qty') or 0))
        pnl, pct = float(t['pnl']), float(t.get('pct') or 0)
        real = fill is not None and entry > 0
        if real:
            pnl, pct = (fill - entry) * qty, fill / entry - 1
        out.append({'pnl': pnl, 'pct': pct, 'notional': entry * qty, 'logged_pnl': float(t['pnl']),
                    'real_fill': real, 'date': str(t.get('timestamp', ''))[:10]})
    return out


def score_return(rows, ret_key='bot_return', spy_key='spy_return'):
    """Since-start return of a bot and SPY from a scorecard.csv (both since that file's first row)."""
    if not rows:
        return None, None, None, None
    last = rows[-1]
    return float(last[ret_key]), float(last[spy_key]), rows[0]['date'], last['date']


# ── live bots ────────────────────────────────────────────────────────
def live_bot(name, folder, cost_side, what):
    trades = live_trades(ROOT / folder / 'trade_log.json', ROOT / folder / 'broker_orders.json')
    stats = trade_stats(trades, cost_side)
    stats['pnl_logged'] = round(sum(t['logged_pnl'] for t in trades), 2)
    stats['real_fills'] = sum(t['real_fill'] for t in trades)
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
    return 'Behind the control copy - keep the live rule'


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
    control = next((t for t in tests if t['name'].startswith('control')), tests[0] if tests else None)
    for t in tests:
        t['verdict'] = verdict(t, control, min_trades) if control else '-'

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
    L.append('| Bot | Trades | Win rate | Avg win | Avg loss | Win/loss | P&L (real fills) | P&L after est. costs | Bot log estimate |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for b in (b1, b2):
        L.append(stats_row(b['name'], b['stats'], money(b['stats']['pnl_logged'])))
    L.append('')
    L.append('Real Alpaca fill prices used for '
             + ' and '.join(f"{b['stats']['real_fills']} of {b['stats']['trades']} {b['name']} trades" for b in (b1, b2))
             + '. Any others use the logged estimate until the next refresh of the order history. '
               'The log estimate is the last price the bot saw before selling, shown only for comparison.')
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
             'days, with one rule changed. A test is judged against the control copy after '
             f'{min_trades}+ trades each.')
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
    if control:
        cs = control['stats']
        since = control['started'] or ''
        live_same = [t for t in live_trades(ROOT / 'state_dt100' / 'trade_log.json',
                                          ROOT / 'state_dt100' / 'broker_orders.json') if t['date'] >= since]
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
    L.append(f'3. Let it run forward next to the control copy until both have {min_trades}+ trades.')
    L.append('4. Only a test that beats the control copy after costs moves to a live bot. That live bot\'s '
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

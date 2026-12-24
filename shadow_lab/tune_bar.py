#!/usr/bin/env python3
"""
SHADOW LAB - pre-market bar tuner (runs about an hour before the market opens).

DISCLAIMER: Independent personal project. Not tied to any employer or agency.
Public market data and simulated money only. No internal or personal data (no SSNs/PHI).
Educational, not investment advice.

WHAT IT DOES
  Looks at the yardstick test (control-low-bar) and moves the lab's confidence bar by at most one step:
    1. LAB DID NOT RUN on the last market day      -> change nothing, exit 2 so somebody looks at it.
    2. JUNK: 20+ closed trades at this bar and the average trade loses money after costs -> raise 2 points.
    3. QUIET: no buy on the last market day        -> lower 2 points, but not back to a bar that was
                                                      judged junk in the last 14 days.
    4. otherwise                                   -> leave it alone.
  The bar always stays between 54% and 68%. All low-bar tests move together, so they stay comparable.
  It edits only shadow_lab/candidates.json and shadow_lab/bar_history.csv. The live bots are never touched.
"""
import csv
import json
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parent
CONFIG = LAB / 'candidates.json'
HISTORY = LAB / 'bar_history.csv'
FIELDS = ['changed_at_utc', 'old_bar', 'new_bar', 'why', 'note']
STEP, LOWEST, HIGHEST = 0.02, 0.54, 0.68
JUNK_TRADES, JUNK_MEMORY_DAYS = 20, 14


def decide(bar, broker, history, last_market_day, ran_days, today):
    """Returns (action, new_bar, note). action: alert, raise, lower or hold."""
    since = datetime.fromisoformat(history[-1]['changed_at_utc'])
    if last_market_day < since.date():
        return 'hold', bar, 'This bar has not had a full market day yet.'
    if last_market_day.isoformat() not in ran_days:
        return 'alert', bar, f'The lab has no end-of-day record for {last_market_day}. It may not be running.'

    mine = [t for t in broker['closed'] if datetime.fromisoformat(t['opened']) >= since]
    if len(mine) >= JUNK_TRADES:
        avg = sum(t['pct'] for t in mine) / len(mine)
        if avg < 0:
            new = min(round(bar + STEP, 2), HIGHEST)
            note = f'{len(mine)} trades at {bar:.0%} lost {abs(avg):.2%} each on average, after costs.'
            return ('raise', new, note) if new > bar else ('hold', bar, note + ' Already at the highest bar.')

    opened = [t['opened'] for t in broker['closed']] + [p['opened'] for p in broker['positions'].values()]
    buys = sum(o[:10] == last_market_day.isoformat() for o in opened)
    if buys:
        return 'hold', bar, f'{buys} buys on {last_market_day}, {len(mine)} closed trades at this bar so far.'
    new = max(round(bar - STEP, 2), LOWEST)
    if new >= bar:
        return 'hold', bar, f'No buys on {last_market_day}, but the bar is already at its lowest.'
    for h in history:
        recent = datetime.fromisoformat(h['changed_at_utc']).date() >= today - timedelta(days=JUNK_MEMORY_DAYS)
        if h['why'] == 'raise' and recent and new <= float(h['old_bar']) + 1e-9:
            return 'hold', bar, f'No buys on {last_market_day}, but {new:.0%} was judged junk recently.'
    return 'lower', new, f'No buys on {last_market_day}.'


def set_bar(text, old, new):
    """Change every "confidence_bar": old to new, leaving the rest of the file exactly as it is."""
    out, n = re.subn(r'("confidence_bar":\s*)' + re.escape(str(old)) + r'(?=\s*[,}\n])', rf'\g<1>{new}', text)
    if not n:
        raise ValueError(f'no confidence_bar {old} found')
    return out


def last_completed_market_day(today):
    """From Alpaca's calendar, so weekends and holidays never count as quiet days."""
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetCalendarRequest
    c = TradingClient(os.environ['SHADOW_ALPACA_API_KEY'], os.environ['SHADOW_ALPACA_SECRET_KEY'], paper=True)
    days = c.get_calendar(GetCalendarRequest(start=today - timedelta(days=10), end=today - timedelta(days=1)))
    return max(d.date for d in days)


def main():
    import pytz
    today = datetime.now(pytz.timezone('America/New_York')).date()
    text = CONFIG.read_text()
    cfg = json.loads(text)
    yard = next(c for c in cfg['candidates'] if c['name'] == cfg['yardstick'])
    run = LAB / 'runs' / yard['name']
    broker = json.loads((run / 'broker.json').read_text()) if (run / 'broker.json').exists() \
        else {'closed': [], 'positions': {}}
    ran = {r['date'] for r in csv.DictReader(open(run / 'equity.csv'))} if (run / 'equity.csv').exists() else set()
    history = list(csv.DictReader(open(HISTORY)))
    bar = yard['confidence_bar']
    action, new, note = decide(bar, broker, history, last_completed_market_day(today), ran, today)
    print(f'BAR CHECK {today}: {action.upper()} | bar {bar:.0%} -> {new:.0%} | {note}')
    if new != bar:
        CONFIG.write_text(set_bar(text, bar, new))
        with open(HISTORY, 'a', newline='') as f:
            csv.DictWriter(f, FIELDS, lineterminator='\n').writerow(dict(
                changed_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                old_bar=bar, new_bar=new, why=action, note=note))
    return 2 if action == 'alert' else 0


if __name__ == '__main__':
    sys.exit(main())

"""
SHADOW LAB - Bot 0 exits ("ride the winners").

DISCLAIMER: Independent personal project. Not tied to any employer or agency.
Public market data and simulated money only. No internal or personal data (no SSNs/PHI).
Educational, not investment advice.

WHAT BOT 0 IS
  Bot 2's engine, Bot 2's buy rule, Bot 2's ~100 stocks and Bot 2's stop-loss + profit locks.
  Only the SELLING changes, so comparing Bot 0 with control-bot2-copy shows whether these exits help:

  1. CANDLE DIP  - a winner is allowed to wiggle. It is sold only when the last TWO finished
                   15-minute candles are both red (close < open) AND the last one closed below the
                   9-candle average (EMA 9). One red candle, or red candles that stay above the
                   average, is treated as normal breathing. Only candles that started after the buy
                   count, so a fresh buy is not sold on candles from before it was bought.
  2. CARRY       - at the end of the day a position is KEPT overnight if it is up at least +1%
                   and its price is above the EMA 9. Everything else is sold, as before.
                   At most 2 nights (same as Bot 1), then it is sold at the close.
  3. CARRY FLOOR - a position held overnight is sold if it falls to its buy price or lower
                   (same breakeven floor as Bot 1), so a carried winner never turns into a loss
                   on the bot's watch. A gap down at the open can still cause a loss.
  4. MORNING DIP - at the first check of the day (before 10:30 am New York), a position held
                   overnight is sold if its price is below today's opening price, i.e. it has been
                   falling since the open.

  Bot 2's own exits still run after these: -2% stop, breakeven once up +1.5%, +2% floor once up
  +4%, trailing 5% below the peak once up +6% (never below +3%).

  LIMIT: the shadow lab checks once an hour (plus 3:55 pm), not every minute, so every rule here
  acts at the next check, not the moment it happens.

  The rules below are plain functions of prices, so tests/test_bot0_exits.py checks them by hand.
"""
import json
from datetime import datetime
from pathlib import Path

CARRY_MIN_PCT = 0.01        # up >= +1% at the close -> may be kept overnight
MAX_NIGHTS = 2              # then sold at the close
EMA_SPAN = 9                # the short-term average used by the dip and carry rules
DIP_RED_CANDLES = 2         # red 15-minute candles in a row that count as a dip
MORNING_CHECK_BEFORE = (10, 30)   # the morning-dip rule only acts at checks before 10:30 am ET


# ══════════════════════════════════════════════════════════════════════
# PURE RULES (no broker, no network) - tested by hand
# ══════════════════════════════════════════════════════════════════════
def ema(closes, span=EMA_SPAN):
    """Exponential moving average of a list of closes (same formula as pandas ewm(adjust=False))."""
    k = 2.0 / (span + 1)
    out = None
    for c in closes:
        out = c if out is None else c * k + out * (1 - k)
    return out


def candle_dip(bars, entry_time=None, n=DIP_RED_CANDLES, span=EMA_SPAN):
    """True when the last n finished candles are all red and the last close is below the EMA.

    bars: list of dicts with 'time', 'open', 'close' (finished 15-minute candles, oldest first).
    entry_time: when the position was bought; candles that started before it are ignored for the
    red-candle count (the EMA still uses all candles).
    """
    if len(bars) < n:
        return False
    last = bars[-n:]
    if entry_time is not None and any(b['time'] < entry_time for b in last):
        return False
    if not all(b['close'] < b['open'] for b in last):
        return False
    return last[-1]['close'] < ema([b['close'] for b in bars], span)


def should_carry(pct, price, ema_value, nights):
    """End of day: keep overnight only if up >= +1%, above the EMA, and fewer than MAX_NIGHTS so far."""
    return nights < MAX_NIGHTS and pct >= CARRY_MIN_PCT and ema_value is not None and price > ema_value


def morning_dip(price, today_open, hm):
    """First check of the day: a carried position that is below today's open is falling - sell."""
    return hm < MORNING_CHECK_BEFORE and today_open is not None and price < today_open


def carry_floor(price, entry):
    """A carried position never falls back below its buy price on the bot's watch."""
    return price <= entry


# ══════════════════════════════════════════════════════════════════════
# HOOK INTO THE ENGINE (shadow lab only)
# ══════════════════════════════════════════════════════════════════════
class Bot0Exits:
    def __init__(self, bot, broker, run_dir):
        self.bot, self.broker = bot, broker
        self.path = Path(run_dir) / 'bot0_exits.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {'carried': {}}
        self.engine_manage = bot.manage_open_positions
        self.engine_close_all = bot.close_all_positions

    def save(self):
        self.path.write_text(json.dumps(self.state, indent=1))

    def _bars(self, sym):
        df = self.bot.fetch_bars(sym, bars=60, complete_only=True)
        return [{'time': t, 'open': float(r['open']), 'close': float(r['close'])} for t, r in df.iterrows()]

    def _entry_time(self, sym):
        opened = self.broker.state['positions'].get(sym, {}).get('opened')
        if not opened:
            return None
        import pandas as pd
        return pd.Timestamp(opened).tz_convert('America/New_York')

    def _sell(self, sym, pos, reason):
        self.bot.place_sell(sym, pos, reason)
        self.state['carried'].pop(sym, None)

    # ── every scan: Bot 0's rules first, then Bot 2's stop-loss and profit locks ──
    def manage(self):
        bot, log = self.bot, self.bot.log
        now = bot.now_et()
        hm = (now.hour, now.minute)
        today = now.strftime('%Y-%m-%d')
        for sym, pos in bot.get_positions().items():
            if sym not in bot.WATCHLIST:
                continue
            try:
                entry, price = float(pos.avg_entry_price), float(pos.current_price)
                carried = self.state['carried'].get(sym)
                if carried and carried.get('last_night') != today:
                    if carry_floor(price, entry):
                        log.info(f'  {sym:5s}: 🌙 BOT0 CARRY FLOOR | {price / entry - 1:+.1%} — back to the buy price, selling')
                        self._sell(sym, pos, 'BOT0_CARRY_FLOOR')
                        continue
                    bars = self._bars(sym)
                    today_bars = [b for b in bars if b['time'].strftime('%Y-%m-%d') == today]
                    today_open = today_bars[0]['open'] if today_bars else None
                    if morning_dip(price, today_open, hm):
                        log.info(f'  {sym:5s}: 🌅 BOT0 MORNING DIP | ${price:.2f} below today\'s open ${today_open:.2f} — selling')
                        self._sell(sym, pos, 'BOT0_MORNING_DIP')
                        continue
                else:
                    bars = self._bars(sym)
                if candle_dip(bars, self._entry_time(sym)):
                    log.info(f'  {sym:5s}: 🕯️ BOT0 CANDLE DIP | 2 red candles, closed below EMA{EMA_SPAN} — selling at {price / entry - 1:+.1%}')
                    self._sell(sym, pos, 'BOT0_CANDLE_DIP')
            except Exception as e:                     # one stock's data problem never stops the scan
                log.warning(f'  {sym}: Bot 0 exit check skipped ({e})')
        self.save()
        self.engine_manage()                           # Bot 2's -2% stop and profit locks
        held = set(self.broker.state['positions'])
        for sym in list(self.state['carried']):        # forget anything the engine just sold
            if sym not in held:
                self.state['carried'].pop(sym)
        self.save()

    # ── end of day: carry the winners, sell the rest ──
    def close_all(self, reason='EOD'):
        bot, log = self.bot, self.bot.log
        today = bot.now_et().strftime('%Y-%m-%d')
        for sym, pos in bot.get_positions().items():
            if sym not in bot.WATCHLIST:
                continue
            entry, price = float(pos.avg_entry_price), float(pos.current_price)
            pct = price / entry - 1
            info = self.state['carried'].get(sym, {'nights': 0})
            if info.get('last_night') == today:        # already decided today (EOD can run twice)
                continue
            try:
                e = ema([b['close'] for b in self._bars(sym)])
            except Exception as ex:
                log.warning(f'  {sym}: no candles for the carry check ({ex}) - selling')
                e = None
            if should_carry(pct, price, e, info.get('nights', 0)):
                info = {'nights': info.get('nights', 0) + 1, 'last_night': today, 'entry': entry}
                self.state['carried'][sym] = info
                log.info(f'  {sym:5s}: 🌙 BOT0 CARRY OVERNIGHT | {pct:+.1%}, above EMA{EMA_SPAN} — night {info["nights"]} of {MAX_NIGHTS}')
            else:
                why = 'max nights reached' if info.get('nights', 0) >= MAX_NIGHTS else 'not up 1% and above its average'
                log.info(f'  {sym:5s}: BOT0 close-out ({why}) at {pct:+.1%}')
                self._sell(sym, pos, reason)
        self.save()

    def carried_symbols(self):
        return set(self.state['carried'])


def install(bot, broker, run_dir):
    """Swap Bot 0's exits into the engine. Returns the Bot0Exits object."""
    x = Bot0Exits(bot, broker, run_dir)
    bot.manage_open_positions = x.manage
    bot.close_all_positions = x.close_all
    return x

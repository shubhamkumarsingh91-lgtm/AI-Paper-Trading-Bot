"""
Hand-checked tests for Bot 0's exit rules (shadow_lab/bot0_exits.py) and its end-of-day carry.

Independent personal project, not tied to any employer or agency. Simulated money only.
"""
import json
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from shadow_lab import bot0_exits as b0
from shadow_lab.fake_broker import FakeBroker

NY = 'America/New_York'


def t(hm, day='2026-12-21'):
    return pd.Timestamp(f'{day} {hm}', tz=NY)


def bar(hm, o, c, day='2026-12-21'):
    return {'time': t(hm, day), 'open': o, 'close': c}


# ── EMA ──────────────────────────────────────────────────────────────
def test_ema_matches_pandas():
    closes = [10, 11, 12, 11, 13, 14, 12, 15, 16, 15]
    assert b0.ema(closes, 9) == pytest.approx(pd.Series(closes).ewm(span=9, adjust=False).mean().iloc[-1])


def test_ema_by_hand_span_3():
    # k = 2/(3+1) = 0.5 ; 10 -> 0.5*12 + 0.5*10 = 11 -> 0.5*14 + 0.5*11 = 12.5
    assert b0.ema([10, 12, 14], 3) == pytest.approx(12.5)


# ── candle dip ───────────────────────────────────────────────────────
def rising_then(last_two):
    # 8 green candles climbing 100 -> 108, then the two candles under test
    bars = [bar(f'{9 + (i * 15 + 30) // 60}:{(i * 15 + 30) % 60:02d}', 100 + i, 101 + i) for i in range(8)]
    return bars + last_two


def test_two_red_candles_below_average_is_a_dip():
    bars = rising_then([bar('11:30', 108, 106), bar('11:45', 106, 103)])
    # EMA9 of closes 101..108,106,103 is about 104.9, last close 103 is below it, both red -> dip
    assert b0.ema([b['close'] for b in bars]) > 103
    assert b0.candle_dip(bars) is True


def test_one_red_candle_is_just_breathing():
    bars = rising_then([bar('11:30', 108, 110), bar('11:45', 110, 104)])   # first one is green
    assert b0.candle_dip(bars) is False


def test_two_small_red_candles_above_average_are_not_a_dip():
    bars = rising_then([bar('11:30', 108.6, 108.4), bar('11:45', 108.4, 108.2)])
    # both red, but 108.2 is above the EMA9 (~106.6) -> still a healthy uptrend, keep holding
    assert b0.ema([b['close'] for b in bars]) < 108.2
    assert b0.candle_dip(bars) is False


def test_candles_from_before_the_buy_do_not_count():
    bars = rising_then([bar('11:30', 108, 106), bar('11:45', 106, 103)])
    assert b0.candle_dip(bars, entry_time=t('11:40')) is False   # the 11:30 candle started before the buy
    assert b0.candle_dip(bars, entry_time=t('11:30')) is True


# ── carry, morning dip, floor ────────────────────────────────────────
def test_should_carry():
    assert b0.should_carry(0.012, 101.2, 100.5, 0) is True          # up 1.2%, above average
    assert b0.should_carry(0.009, 100.9, 100.5, 0) is False         # up 0.9% - not enough
    assert b0.should_carry(0.020, 102.0, 102.5, 0) is False         # below its average - fading
    assert b0.should_carry(0.050, 105.0, 104.0, 2) is False         # already held 2 nights
    assert b0.should_carry(0.050, 105.0, None, 0) is False          # no candles -> do not risk it


def test_morning_dip():
    assert b0.morning_dip(99.5, 100.0, (9, 45)) is True             # below today's open at 9:45
    assert b0.morning_dip(100.5, 100.0, (9, 45)) is False           # above the open - let it run
    assert b0.morning_dip(99.5, 100.0, (10, 45)) is False           # only the first check of the day
    assert b0.morning_dip(99.5, None, (9, 45)) is False


def test_carry_floor():
    assert b0.carry_floor(100.0, 100.0) is True
    assert b0.carry_floor(100.01, 100.0) is False


# ── the engine hook, with a fake engine and the real simulated broker ──
class FakeEngine:
    def __init__(self, broker, bars, now):
        self.broker, self.bars, self._now = broker, bars, now
        self.WATCHLIST = ['AAA', 'BBB']
        self.log = SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)
        self.engine_manage_calls = 0
        self.manage_open_positions = self._engine_manage
        self.close_all_positions = lambda reason='EOD': None

    def _engine_manage(self):
        self.engine_manage_calls += 1

    def now_et(self):
        return self._now

    def get_positions(self):
        return {p.symbol: p for p in self.broker.get_all_positions()}

    def fetch_bars(self, sym, bars=60, complete_only=True):
        rows = self.bars[sym]
        return pd.DataFrame([{'open': r['open'], 'close': r['close']} for r in rows],
                            index=[r['time'] for r in rows])

    def place_sell(self, sym, pos, reason):
        self.broker.submit_order(SimpleNamespace(symbol=sym, qty=pos.qty, side='sell'))
        self.last_reason = reason


def setup(tmp_path, prices, bars, now):
    broker = FakeBroker(tmp_path / 'broker.json', price_fn=lambda s: prices[s], cost_bps=0, start_cash=100_000)
    for s in prices:
        broker.submit_order(SimpleNamespace(symbol=s, qty=10, side='buy'))
        broker.state['positions'][s]['opened'] = '2026-12-21T15:00:00+00:00'   # 10:00 am New York
    eng = FakeEngine(broker, bars, now)
    x = b0.install(eng, broker, tmp_path)
    return eng, broker, x


def test_eod_carries_the_winner_and_sells_the_rest(tmp_path):
    prices = {'AAA': 100.0, 'BBB': 100.0}
    up = [bar(f'{10 + i // 4}:{(i % 4) * 15:02d}', 100 + i * 0.25, 100.25 + i * 0.25) for i in range(10)]
    eng, broker, x = setup(tmp_path, prices, {'AAA': up, 'BBB': up}, datetime(2026, 12, 21, 15, 55))
    prices['AAA'], prices['BBB'] = 103.0, 100.5        # AAA +3% and above its average; BBB only +0.5%
    eng.close_all_positions('EOD')
    assert set(broker.state['positions']) == {'AAA'}
    saved = json.loads((tmp_path / 'bot0_exits.json').read_text())
    assert saved['carried']['AAA']['nights'] == 1
    eng.close_all_positions('EOD')                       # a second EOD call the same day changes nothing
    assert set(broker.state['positions']) == {'AAA'}
    assert x.carried_symbols() == {'AAA'}


def test_next_morning_dip_sells_the_carried_stock(tmp_path):
    prices = {'AAA': 100.0}
    up = [bar(f'{10 + i // 4}:{(i % 4) * 15:02d}', 100 + i * 0.25, 100.25 + i * 0.25) for i in range(10)]
    eng, broker, x = setup(tmp_path, prices, {'AAA': up}, datetime(2026, 12, 21, 15, 55))
    prices['AAA'] = 103.0
    eng.close_all_positions('EOD')
    assert 'AAA' in broker.state['positions']
    # next morning 9:45: opened at 103.5, now 102.8 -> still +2.8% (above the floor) but falling since the open
    eng.bars['AAA'] = up + [bar('9:30', 103.5, 102.9, day='2026-12-22')]
    eng._now = datetime(2026, 12, 22, 9, 45)
    prices['AAA'] = 102.8
    eng.manage_open_positions()
    assert broker.state['positions'] == {}
    assert eng.last_reason == 'BOT0_MORNING_DIP'
    assert x.carried_symbols() == set()
    assert eng.engine_manage_calls == 1                 # Bot 2's stop-loss and locks still ran


def test_carried_stock_back_at_buy_price_is_sold(tmp_path):
    prices = {'AAA': 100.0}
    up = [bar(f'{10 + i // 4}:{(i % 4) * 15:02d}', 100 + i * 0.25, 100.25 + i * 0.25) for i in range(10)]
    eng, broker, x = setup(tmp_path, prices, {'AAA': up}, datetime(2026, 12, 21, 15, 55))
    prices['AAA'] = 103.0
    eng.close_all_positions('EOD')
    eng._now = datetime(2026, 12, 22, 11, 45)
    prices['AAA'] = 99.9                                # gapped down overnight, below the 100 buy price
    eng.manage_open_positions()
    assert eng.last_reason == 'BOT0_CARRY_FLOOR'
    assert broker.state['closed'][-1]['pnl'] == pytest.approx(-1.0)   # (99.9 - 100) x 10, no cost in this test

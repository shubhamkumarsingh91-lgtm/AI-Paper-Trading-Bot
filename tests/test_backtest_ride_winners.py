"""
Hand-checked tests for backtest_ride_winners.py (Bot 0's exits replayed on history).
Independent personal project, not tied to any employer or agency. Synthetic data only.
"""
import os, sys, tempfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('STATE_DIR', tempfile.mkdtemp())
import meta_filter as mf                    # noqa: E402
import backtest_ride_winners as rw          # noqa: E402

DAYS = ('2026-10-19', '2026-10-20', '2026-10-21', '2026-10-22')


def bars(*day_closes, opens=None):
    """26 regular-hours 15-min bars a day. Each bar opens at the previous close; opens={bar: price} overrides."""
    idx = pd.DatetimeIndex([t for d, _ in zip(DAYS, day_closes)
                            for t in pd.date_range(f'{d} 09:30', periods=26, freq='15min', tz='America/New_York')])
    c = np.array([x for d in day_closes for x in d], float)
    o = np.r_[c[0], c[:-1]]
    for k, v in (opens or {}).items():
        o[k] = v
    return o, c, (idx.hour * 60 + idx.minute).to_numpy(), idx.normalize().to_numpy()


UP = [100.0] * 2 + [101.2] * 24             # bought at 100 (bar 1 open), +1.2% from bar 2 on
UP[3:] = [101.2 + 0.001 * k for k in range(23)]   # drifts up a hair so the price stays above its EMA


def test_both_rules_off_is_identical_to_the_live_exit():
    rng = np.random.default_rng(3)
    for _ in range(300):
        d1 = list(100 * np.exp(np.cumsum(rng.normal(0, 0.006, 26))))
        d2 = list(d1[-1] * np.exp(np.cumsum(rng.normal(0, 0.006, 26))))
        x = bars(d1, d2)
        i = int(rng.integers(1, 24))
        assert rw.make_exit(False, False)(*x, i) == mf.simulate_exit(*x, i)


def test_candle_dip_needs_two_red_candles_after_the_buy():
    # bought at bar 1 open = 100. Bar 2 closes 101 (green), bars 3 and 4 close 100.6 and 100.2 (red, red).
    # EMA 9 (k = 0.2): 100, 100, 100.2, 100.28, 100.264 -> 100.2 is below it -> sold on bar 4.
    d1 = [100.0, 100.0, 101.0, 100.6, 100.2] + [100.2] * 21
    assert rw.make_exit(True, False)(*bars(d1), 1) == (100.2, 'CANDLE_DIP', 4)
    # live exits ignore it and sell at the 15:45 open
    assert rw.make_exit(False, False)(*bars(d1), 1) == (100.2, 'EOD', 25)
    # bought at bar 4: only one red candle since the buy -> no dip on bar 4, held to the close
    assert rw.make_exit(True, False)(*bars(d1), 4)[1:] == ('EOD', 25)


def test_winner_is_carried_then_sold_at_the_floor():
    # day 2 opens above the buy price; first candle green (101.3 -> 101.4); second closes 99.9 <= 100 -> floor
    d2 = [101.4, 99.9] + [99.9] * 24
    assert rw.make_exit(False, True)(*bars(UP, d2, opens={26: 101.3}), 1) == (99.9, 'CARRY_FLOOR', 27)


def test_morning_dip_acts_only_on_the_first_candle():
    # first candle of day 2: open 102, close 101.5 -> below today's open -> sold
    assert rw.make_exit(False, True)(*bars(UP, [101.5] * 26, opens={26: 102.0}), 1) == (101.5, 'MORNING_DIP', 26)
    # first candle green (101.3 -> 101.4), second below today's open (101.25): not a morning dip any more
    d2 = [101.4, 101.25] + [101.25] * 24
    assert rw.make_exit(False, True)(*bars(UP, d2, opens={26: 101.3}), 1)[1] != 'MORNING_DIP'


def test_carried_at_most_two_nights():
    # keeps drifting up: carried after day 1 and day 2, sold at the 15:45 open of day 3 (bar 52 + 25 = 77)
    drift = lambda start: [start + 0.001 * k for k in range(1, 27)]
    x = bars(UP, drift(101.3), drift(101.4), drift(101.5))
    price, why, j = rw.make_exit(False, True)(*x, 1)
    assert (why, j) == ('CARRY_EOD', 77) and price == x[0][77]


def test_small_winner_and_winner_below_its_average_are_sold():
    # +0.8% at 15:45: under +1% -> sold
    d1 = [100.0] * 2 + [100.8] * 24
    assert rw.make_exit(False, True)(*bars(d1, [103.0] * 26), 1) == (100.8, 'EOD', 25)
    # +1.1% at 15:45 but falling from +1.4%, so under its EMA 9 -> sold
    d1 = [100.0] * 2 + [101.4] * 22 + [101.1] * 2
    assert rw.make_exit(False, True)(*bars(d1, [103.0] * 26), 1) == (101.1, 'EOD', 25)

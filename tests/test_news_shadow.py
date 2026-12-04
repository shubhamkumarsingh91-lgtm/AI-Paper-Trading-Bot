# Hand-checked tests for news_shadow.py (independent personal project; synthetic numbers only).
import math
import pandas as pd
import news_shadow as ns


def bars(rows):
    idx = pd.DatetimeIndex([pd.Timestamp(f'2026-12-04 {t}', tz='America/New_York') for t, *_ in rows])
    return pd.DataFrame([r[1:] for r in rows], index=idx, columns=['open', 'high', 'low', 'close'])


def test_hold_to_close_with_gap_and_cost():
    b = bars([('09:30', 101, 102, 100, 100), ('09:45', 100, 101, 99.5, 100.5), ('15:45', 101, 103, 100.5, 102)])
    r = ns.simulate_day(b, prev_close=100)
    assert math.isclose(r['gap'], 0.01)
    assert r['entry'] == 100 and r['exit'] == 102 and r['reason'] == 'CLOSE'
    assert math.isclose(r['ret'], 0.02 - 0.0006)


def test_stop_hit_inside_bar():
    b = bars([('09:30', 100, 100, 100, 100), ('09:45', 100, 100, 97.9, 99), ('15:45', 99, 105, 99, 105)])
    r = ns.simulate_day(b, prev_close=100)
    assert r['reason'] == 'STOP' and math.isclose(r['exit'], 98.0)


def test_gap_through_stop_sells_at_open():
    b = bars([('09:30', 100, 100, 100, 100), ('09:45', 100, 100, 99, 99), ('10:00', 97, 97, 96, 96.5)])
    r = ns.simulate_day(b, prev_close=100)
    assert r['reason'] == 'STOP_GAP' and r['exit'] == 97


def test_no_945_bar_means_no_trade():
    assert ns.simulate_day(bars([('09:30', 1, 1, 1, 1), ('10:00', 1, 1, 1, 1)]), 1) is None


def test_summary_counts_days_won():
    res = pd.DataFrame({'date': ['d1'] * 3 + ['d2'] * 3, 'group': ['news', 'current', 'SPY'] * 2,
                        'symbol': ['A', 'B', 'SPY'] * 2, 'ret': [0.01, 0.0, 0.005, -0.01, 0.0, 0.0],
                        'gap': [0.0] * 6, 'reason': ['CLOSE'] * 6})
    s = ns.summarize(res)
    assert 'beat the current watchlist on 1 of 2 days' in s
    assert 'beat SPY on 1 of 2 days' in s

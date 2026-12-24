"""Hand-checked tests for shadow_lab/tune_bar.py. Independent personal project, simulated money only."""
import csv
import json
from datetime import date
from pathlib import Path

import pytest

from shadow_lab import tune_bar as tb

START = [{'changed_at_utc': '2026-12-24T07:00:00+00:00', 'old_bar': '', 'new_bar': '0.58', 'why': 'start', 'note': ''}]
MON, TUE = date(2026, 12, 28), date(2026, 12, 29)


def trades(n, pct, day='2026-12-28'):
    return [{'opened': f'{day}T15:46:00+00:00', 'pct': pct} for _ in range(n)]


def run(closed=(), positions=None, hist=START, last=MON, ran=('2026-12-28',), today=TUE, bar=0.58):
    return tb.decide(bar, {'closed': list(closed), 'positions': positions or {}}, hist, last, set(ran), today)[:2]


def test_quiet_day_lowers_one_step():
    assert run() == ('lower', 0.56)


def test_trading_day_holds():
    assert run(trades(1, 0.01)) == ('hold', 0.58)
    assert run(positions={'AAA': {'opened': '2026-12-28T15:46:00+00:00'}}) == ('hold', 0.58)   # still open counts


def test_junk_raises_only_after_20_trades():
    assert run(trades(19, -0.01)) == ('hold', 0.58)
    assert run(trades(20, -0.01)) == ('raise', 0.60)
    assert run(trades(20, 0.001)) == ('hold', 0.58)
    # 10 x +1% and 10 x -1.2% = -0.1% a trade -> junk
    assert run(trades(10, 0.01) + trades(10, -0.012)) == ('raise', 0.60)


def test_trades_from_an_older_bar_do_not_count():
    assert run(trades(30, -0.01, '2026-12-22') + trades(1, 0.01)) == ('hold', 0.58)


def test_lab_not_running_never_changes_the_bar():
    assert run(ran=()) == ('alert', 0.58)


def test_new_bar_gets_a_full_day_first():
    assert run(last=date(2026, 12, 23), today=date(2026, 12, 24), ran=()) == ('hold', 0.58)


def test_does_not_fall_back_to_a_bar_just_judged_junk():
    h = START + [{'changed_at_utc': '2026-12-28T12:30:00+00:00', 'old_bar': '0.58', 'new_bar': '0.6', 'why': 'raise', 'note': ''}]
    assert run(hist=h, bar=0.60) == ('hold', 0.60)
    later = dict(last=date(2027, 1, 12), ran=('2027-01-12',), today=date(2027, 1, 13))      # 16 days later
    assert run(hist=h, bar=0.60, **later) == ('lower', 0.58)


def test_limits():
    assert run(bar=0.54) == ('hold', 0.54)
    assert run(trades(20, -0.01), bar=0.68) == ('hold', 0.68)


def test_real_config_can_be_edited_and_matches_history():
    lab = Path(tb.__file__).parent
    text = (lab / 'candidates.json').read_text()
    cfg = json.loads(text)
    bar = next(c for c in cfg['candidates'] if c['name'] == cfg['yardstick'])['confidence_bar']
    assert float(list(csv.DictReader(open(lab / 'bar_history.csv')))[-1]['new_bar']) == bar
    new = json.loads(tb.set_bar(text, bar, 0.55))
    want = json.loads(text)
    for c in want['candidates']:
        if 'confidence_bar' in c:
            c['confidence_bar'] = 0.55
    assert new == want
    with pytest.raises(ValueError):
        tb.set_bar(text, 0.99, 0.5)

"""
Hand-checked tests for the Shadow Lab (shadow_lab/fake_broker.py and shadow_lab/scorecard.py).
Every expected number below was worked out by hand; the arithmetic is in the comments.

Independent personal project, not tied to any employer or agency. Simulated money only.
"""
import json
from types import SimpleNamespace

import pytest

from shadow_lab.fake_broker import FakeBroker
from shadow_lab import scorecard as sc


def make_broker(tmp_path, prices, bps=5.0):
    return FakeBroker(tmp_path / 'broker.json', price_fn=lambda s: prices[s], cost_bps=bps, start_cash=100_000)


def order(sym, qty, side):
    return SimpleNamespace(symbol=sym, qty=qty, side=SimpleNamespace(value=side))


def test_buy_pays_cost(tmp_path):
    prices = {'AAA': 100.0}
    b = make_broker(tmp_path, prices)
    b.submit_order(order('AAA', 10, 'buy'))
    # fill = 100 x 1.0005 = 100.05 ; cash = 100,000 - 10 x 100.05 = 98,999.50
    assert b.state['positions']['AAA']['avg_entry_price'] == pytest.approx(100.05)
    assert b.state['cash'] == pytest.approx(98_999.50)
    # equity marks at the market price, not the fill: 98,999.50 + 10 x 100 = 99,999.50
    assert b.equity() == pytest.approx(99_999.50)


def test_round_trip_pnl_includes_both_costs(tmp_path):
    prices = {'AAA': 100.0}
    b = make_broker(tmp_path, prices)
    b.submit_order(order('AAA', 10, 'buy'))
    prices['AAA'] = 102.0
    b.submit_order(order('AAA', 10, 'sell'))
    t = b.state['closed'][0]
    # sell fill = 102 x 0.9995 = 101.949 ; pnl = (101.949 - 100.05) x 10 = 18.99
    assert t['exit_fill'] == pytest.approx(101.949)
    assert t['pnl'] == pytest.approx(18.99)
    # pct = 101.949 / 100.05 - 1 = 0.018980...
    assert t['pct'] == pytest.approx(101.949 / 100.05 - 1, abs=1e-6)
    # cash back = 98,999.50 + 1,019.49 = 100,018.99 ; no position left
    assert b.state['cash'] == pytest.approx(100_018.99)
    assert b.state['positions'] == {}


def test_flat_price_loses_exactly_the_costs(tmp_path):
    prices = {'AAA': 50.0}
    b = make_broker(tmp_path, prices)
    b.submit_order(order('AAA', 100, 'buy'))
    b.submit_order(order('AAA', 100, 'sell'))
    # buy 50.025, sell 49.975 -> -0.05 x 100 = -5.00 (0.10% of $5,000)
    assert b.state['closed'][0]['pnl'] == pytest.approx(-5.00)


def test_positions_look_like_alpaca_and_state_persists(tmp_path):
    prices = {'AAA': 100.0}
    b = make_broker(tmp_path, prices)
    b.submit_order(order('AAA', 10, 'buy'))
    prices['AAA'] = 101.0
    p = b.get_all_positions()[0]
    # unrealized = (101 - 100.05) x 10 = 9.50
    assert float(p.unrealized_pl) == pytest.approx(9.50)
    assert float(p.current_price) == 101.0 and float(p.qty) == 10
    b2 = make_broker(tmp_path, prices)          # reload from disk
    assert b2.state['cash'] == pytest.approx(98_999.50)


def test_sell_without_position_fails(tmp_path):
    b = make_broker(tmp_path, {'AAA': 10.0})
    with pytest.raises(ValueError):
        b.submit_order(order('AAA', 1, 'sell'))


def test_never_reaches_real_alpaca(tmp_path):
    class Spy:
        calls = []
        def __getattr__(self, name):
            self.calls.append(name)
            return lambda *a, **k: SimpleNamespace(is_open=True)
    real = Spy()
    b = FakeBroker(tmp_path / 'b.json', price_fn=lambda s: 10.0, clock_client=real)
    b.get_clock(); b.submit_order(order('AAA', 1, 'buy')); b.get_account(); b.get_orders()
    assert real.calls == ['get_clock']


def test_trade_stats_hand_checked():
    trades = [
        {'pnl': 100.0, 'pct': 0.02, 'notional': 5000.0},
        {'pnl': -50.0, 'pct': -0.01, 'notional': 5000.0},
        {'pnl': 5.0, 'pct': 0.0005, 'notional': 10000.0},
    ]
    s = sc.trade_stats(trades, cost_side=0.0005)
    # costs: 2 x 0.0005 x notional -> 5, 5, 10 = 20 ; after costs: 95, -55, -5 -> total 35
    assert s['est_costs'] == pytest.approx(20.0)
    assert s['pnl_after_costs'] == pytest.approx(35.0)
    # the 3rd trade (+$5 before costs) becomes a -$5 loss after costs
    assert (s['wins'], s['losses']) == (1, 2)
    # avg win pct = 0.02 - 0.001 = 0.019 ; avg loss = (0.011 + 0.0005) / 2 = 0.00575
    assert s['avg_win_pct'] == pytest.approx(0.019)
    assert s['avg_loss_pct'] == pytest.approx(0.00575)
    assert s['win_loss_ratio'] == pytest.approx(round(0.019 / 0.00575, 3))
    # profit factor = 95 / 60
    assert s['profit_factor'] == pytest.approx(round(95 / 60, 3))


def test_checklist():
    good = {'trades': 120, 'pnl_after_costs': 10.0, 'win_loss_ratio': 1.3}
    assert all(ok for _, ok in sc.checklist(good, 0.01))
    bad = {'trades': 99, 'pnl_after_costs': 10.0, 'win_loss_ratio': 1.3}
    assert [ok for _, ok in sc.checklist(bad, 0.01)] == [False, True, True, True]


def test_verdict_rules():
    def t(name, n, avg, pnl):
        return {'name': name, 'stats': {'trades': n, 'avg_pct_per_trade': avg, 'pnl_after_costs': pnl}}
    control = t('control', 40, 0.001, 100)
    assert sc.verdict(control, control, 30) == 'Yardstick'
    assert sc.verdict(t('x', 10, 0.01, 50), control, 30).startswith('Collecting data')
    assert sc.verdict(t('x', 35, 0.002, 50), control, 30).startswith('Ahead of the control copy - candidate')
    assert sc.verdict(t('x', 35, 0.002, -5), control, 30).startswith('Ahead of the control copy, but')
    assert sc.verdict(t('x', 35, 0.0005, 50), control, 30).startswith('Behind')


def test_pick_mode():
    from datetime import datetime
    from shadow_lab.run_shadow import pick_mode
    fri = lambda h, m: datetime(2026, 12, 11, h, m)
    assert pick_mode(fri(9, 20), False) is None
    assert pick_mode(fri(10, 0), True) == 'scan'
    assert pick_mode(fri(15, 52), True) == 'eod'
    assert pick_mode(fri(16, 5), False) == 'eod'      # end of day still runs just after the close
    assert pick_mode(fri(20, 0), False) is None
    assert pick_mode(datetime(2026, 12, 12, 15, 55), False) is None   # Saturday
    assert pick_mode(datetime(2026, 12, 25, 15, 55), False, False) is None    # holiday: no end-of-day run
    assert pick_mode(datetime(2026, 12, 24, 15, 55), False, True) == 'eod'    # 1 pm close: still closes out


def test_confidence_bar_sets_both_bars_even_after_a_model_reload():
    from shadow_lab.run_shadow import apply_confidence_bar
    bot = SimpleNamespace(ML_DECISION_THRESHOLD=0.66, BEAR_MIN_CONF=0.68)
    # stand-in for the engine: a buy must clear both bars
    bot.combined_signal = lambda sym, ml, tv: (
        'BUY' if ml >= max(bot.ML_DECISION_THRESHOLD, bot.BEAR_MIN_CONF) else 'HOLD')
    assert bot.combined_signal('AAA', 0.60, None) == 'HOLD'
    apply_confidence_bar(bot, 0.58)
    bot.ML_DECISION_THRESHOLD = 0.66                 # the engine reloads its model after our settings
    assert bot.combined_signal('AAA', 0.60, None) == 'BUY'
    assert bot.combined_signal('AAA', 0.57, None) == 'HOLD'


def test_confidence_bar_refuses_bad_values_and_unknown_engines():
    from shadow_lab.run_shadow import apply_confidence_bar
    ok = SimpleNamespace(ML_DECISION_THRESHOLD=0.66, BEAR_MIN_CONF=0.68, combined_signal=None)
    for bad in (0.3, 1.0, 58):
        with pytest.raises(ValueError):
            apply_confidence_bar(ok, bad)
    with pytest.raises(ValueError):
        apply_confidence_bar(SimpleNamespace(ML_DECISION_THRESHOLD=0.66, combined_signal=None), 0.58)


def test_candidates_file_keeps_comparisons_fair():
    from pathlib import Path
    cfg = json.loads((Path(__file__).parent.parent / 'shadow_lab' / 'candidates.json').read_text())
    by = {c['name']: c for c in cfg['candidates']}
    yard = by[cfg['yardstick']]
    assert 'confidence_bar' not in by['control-bot2-copy']           # must stay an exact copy of live Bot 2
    for name, c in by.items():
        if name != 'control-bot2-copy' and c['active']:
            assert c['confidence_bar'] == yard['confidence_bar']     # only the tested rule may differ

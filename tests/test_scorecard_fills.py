"""
Hand-checked tests for two Dec 22 2026 changes to the Shadow Lab:
  1. the scorecard uses Alpaca's real fill prices, not the price the bot saw just before selling
  2. the "bot2-no-bear-buys" test really blocks every buy in a bear market, and only there

Independent personal project, not tied to any employer or agency. Simulated money only.
"""
import json
import os

import pytest

os.environ.setdefault('ALPACA_API_KEY', 'test')
os.environ.setdefault('ALPACA_SECRET_KEY', 'test')

from shadow_lab import scorecard as sc                    # noqa: E402
from shadow_lab.fake_broker import FakeBroker             # noqa: E402
from shadow_lab.run_shadow import load_config             # noqa: E402


def sell_row(sym, qty, entry, seen, when):
    return {'action': 'SELL', 'symbol': sym, 'qty': qty, 'entry_price': entry, 'exit_price': seen,
            'pnl': (seen - entry) * qty, 'pct': seen / entry - 1, 'timestamp': when}


def fill_row(sym, qty, price, when, side='sell'):
    return {'symbol': sym, 'side': side, 'qty': qty, 'price': price, 'filled_at': when}


def load(tmp_path, log, orders):
    (tmp_path / 'log.json').write_text(json.dumps(log))
    (tmp_path / 'orders.json').write_text(json.dumps({'orders': orders}))
    return sc.live_trades(tmp_path / 'log.json', tmp_path / 'orders.json')


def test_pnl_uses_the_real_fill_not_the_logged_price(tmp_path):
    # Bot 2's real ORCL trade of Dec 14: 58 shares at 102.495517, saw 100.3005, filled at 100.263793
    t, = load(tmp_path, [sell_row('ORCL', 58.0, 102.495517, 100.3005, '2026-12-14T17:11:00.935187')],
              [fill_row('ORCL', 58.0, 102.495517, '2026-12-14T16:11:26+00:00', side='buy'),
               fill_row('ORCL', 58.0, 100.263793, '2026-12-14T17:11:04.644371+00:00')])
    # logged: (100.3005 - 102.495517) x 58 = -127.31 ; real: (100.263793 - 102.495517) x 58 = -129.44
    assert t['logged_pnl'] == pytest.approx(-127.31, abs=0.01)
    assert t['pnl'] == pytest.approx(-129.44, abs=0.01)
    assert t['pct'] == pytest.approx(100.263793 / 102.495517 - 1)
    assert t['real_fill'] is True


def test_missing_fill_keeps_the_logged_estimate(tmp_path):
    t, = load(tmp_path, [sell_row('AAA', 10, 100.0, 101.0, '2026-12-22T20:51:00')],
              [fill_row('AAA', 10, 100.9, '2026-12-10T20:51:02+00:00'),      # 12 days earlier: another trade
               fill_row('AAA', 11, 100.9, '2026-12-22T20:51:02+00:00')])     # another quantity
    assert t['pnl'] == pytest.approx(10.0)
    assert t['real_fill'] is False


def test_two_same_size_sells_each_get_their_own_fill(tmp_path):
    a, b = load(tmp_path, [sell_row('AAA', 10, 100.0, 101.0, '2026-12-21T15:00:00'),
                           sell_row('AAA', 10, 100.0, 103.0, '2026-12-21T20:51:00')],
                [fill_row('AAA', 10, 102.9, '2026-12-21T20:51:03+00:00'),
                 fill_row('AAA', 10, 100.8, '2026-12-21T15:00:02+00:00')])
    assert a['pnl'] == pytest.approx(8.0)        # (100.8 - 100) x 10
    assert b['pnl'] == pytest.approx(29.0)       # (102.9 - 100) x 10


def test_stop_order_that_filled_before_the_bot_noticed(tmp_path):
    # filled Friday, logged Monday morning
    t, = load(tmp_path, [sell_row('AAA', 10, 100.0, 98.0, '2026-12-21T14:31:00')],
              [fill_row('AAA', 10, 97.9, '2026-12-18T20:58:00+00:00')])
    assert t['pnl'] == pytest.approx(-21.0) and t['real_fill'] is True


def test_no_bear_buys_blocks_bear_market_buys_only(tmp_path, monkeypatch):
    import ai_trading_bot as bot
    cand = next(c for c in load_config()['candidates'] if c['name'] == 'bot2-no-bear-buys')
    assert cand['settings'] == {'BEAR_MIN_CONF': 1.01}

    broker = FakeBroker(tmp_path / 'broker.json', price_fn=lambda s: 100.0)
    monkeypatch.setattr(bot, 'trade_client', broker)
    monkeypatch.setattr(bot, 'get_vix', lambda: None)
    monkeypatch.setattr(bot, 'save_log', lambda row: None)
    monkeypatch.setattr(bot, 'send_telegram', lambda *a, **k: None)
    sure = {'confidence': 1.0, 'score': 1.0, 'reasons': []}           # as sure as the model can ever be

    monkeypatch.setattr(bot, 'get_market_regime', lambda: 'BEAR')
    assert bot.place_buy('AMD', 100.0, 100_000, sure) is True          # live rule: still buys in a bear market
    monkeypatch.setattr(bot, 'BEAR_MIN_CONF', cand['settings']['BEAR_MIN_CONF'])
    assert bot.place_buy('GS', 100.0, 100_000, sure) is False          # this test: never
    monkeypatch.setattr(bot, 'get_market_regime', lambda: 'BULL')
    assert bot.place_buy('DAL', 100.0, 100_000, sure) is True          # bull-market buys are unchanged
    assert sorted(broker.state['positions']) == ['AMD', 'DAL']

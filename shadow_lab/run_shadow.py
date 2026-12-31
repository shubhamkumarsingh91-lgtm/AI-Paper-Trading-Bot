#!/usr/bin/env python3
"""
SHADOW LAB - runs the shadow bots next to the live bots.

DISCLAIMER: Independent personal project. Not tied to any employer or agency.
Public market data and simulated money only. No internal or personal data (no SSNs/PHI).
Educational, not investment advice.

WHAT IT DOES
  Once an hour while the market is open (plus an end-of-day run at 3:55 pm New York), this script
  runs each test in shadow_lab/candidates.json once. Each test is the real Bot 2 engine (ai_trading_bot.py + daytrade100.py), with:
    - Bot 2's latest trained model, copied in fresh every run (same brain as the live bot),
    - only the rule being tested changed,
    - a simulated broker (fake_broker.py) instead of Alpaca, which charges trading costs.
  Nothing here can place a real or paper order, and nothing writes outside shadow_lab/.

USAGE
  python shadow_lab/run_shadow.py                      # all active tests, mode picked by the clock
  python shadow_lab/run_shadow.py --mode eod           # force end of day
  python shadow_lab/run_shadow.py --candidate NAME --mode scan   # one test (used internally)

KEYS
  SHADOW_ALPACA_API_KEY / SHADOW_ALPACA_SECRET_KEY: used only to read prices and the market clock.
  The workflow passes the Regime-Sideways account's keys, which are idle all day except 3:45 pm,
  so the shadow lab never eats into the live day traders' data limits.
"""
import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / 'shadow_lab'
RUNS = LAB / 'runs'
CONFIG = LAB / 'candidates.json'
LIVE_BRAIN = ROOT / 'state_dt100'          # Bot 2's model, read-only
BRAIN_FILES = ('ai_model.xgb', 'meta_filter.pkl')


def load_config():
    return json.loads(CONFIG.read_text())


def pick_mode(now_et, market_open, trading_day=True):
    """eod in the 3:50-4:30 pm window, scan while the market is open, otherwise nothing.

    trading_day=False (a market holiday) means nothing at all. FIX Dec 31 2026: the end-of-day run
    only checked for weekends, so on Dec 25 it ran with no prices and every test crashed. It cannot
    use market_open instead, because it must still run at 3:55 pm on days that close early at 1 pm.
    """
    if not trading_day:
        return None
    hm = (now_et.hour, now_et.minute)
    if (15, 50) <= hm <= (16, 30) and now_et.weekday() < 5:
        return 'eod'
    if market_open and (9, 30) <= hm < (15, 50):
        return 'scan'
    return None


def apply_confidence_bar(bot, bar):
    """Let a test buy at a lower model confidence than live Bot 2 (candidates.json: "confidence_bar").

    The live engine has TWO bars: ML_DECISION_THRESHOLD (picked again at every nightly retrain) and
    BEAR_MIN_CONF (a fixed 68% whenever SPY is below its 50-day average). Lowering only one changes
    nothing in a falling market, so this sets both. The engine reloads the first one together with the
    model, after our settings are applied, so it is set again on every signal.
    """
    bar = float(bar)
    if not 0.5 <= bar < 1:
        raise ValueError(f'confidence_bar must be from 0.5 to below 1, got {bar}')
    for k in ('ML_DECISION_THRESHOLD', 'BEAR_MIN_CONF'):
        if not hasattr(bot, k):
            raise ValueError(f'engine setting {k} not found - confidence_bar would do nothing')
    prev_signal = bot.combined_signal

    def signal_at_bar(symbol, ml, tv):
        bot.ML_DECISION_THRESHOLD = bar
        bot.BEAR_MIN_CONF = bar
        return prev_signal(symbol, ml, tv)
    bot.combined_signal = signal_at_bar


# ══════════════════════════════════════════════════════════════════════
# ONE TEST (runs in its own process, so every test starts from a clean engine)
# ══════════════════════════════════════════════════════════════════════
def run_candidate(cand, mode, cfg, cache_dir):
    name = cand['name']
    run_dir = RUNS / name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Same brain as live Bot 2: copy its model files in fresh (never written back).
    for f in BRAIN_FILES:
        src = LIVE_BRAIN / f
        if not src.exists():
            print(f'[{name}] live model file {src} missing - skipping (the lab never trains its own model)')
            return
        shutil.copy2(src, run_dir / f)

    key = os.environ.get('SHADOW_ALPACA_API_KEY', '')
    secret = os.environ.get('SHADOW_ALPACA_SECRET_KEY', '')
    os.environ['STATE_DIR'] = str(run_dir)
    os.environ['ALPACA_API_KEY'] = key
    os.environ['ALPACA_SECRET_KEY'] = secret
    os.environ['DAYTRADE100_ALPACA_API_KEY'] = key       # daytrade100.py reads these at import
    os.environ['DAYTRADE100_ALPACA_SECRET_KEY'] = secret
    os.environ['DRY_RUN'] = '1'                          # the engine's own scorecard is not written
    for k in ('GEMINI_API_KEY', 'TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID'):
        os.environ.pop(k, None)

    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import ai_trading_bot as bot                         # STATE_DIR = this test's folder
    import daytrade100                                   # applies Bot 2's settings (module cached, so
    # its STATE_DIR='state_dt100' line has no effect: the engine already read ours above)
    assert Path(bot.STATE_DIR).resolve() == run_dir.resolve(), 'shadow test must never use a live folder'

    # ── shared caches: every test sees the exact same prices and model answers ──
    cache_dir = Path(cache_dir)
    real_fetch = bot.fetch_bars

    def cached_fetch(symbol, days=None, bars=550, complete_only=False):
        k = hashlib.md5(repr((symbol, days, bars, complete_only)).encode()).hexdigest()
        f = cache_dir / f'bars_{k}.pkl'
        if f.exists():
            return pickle.loads(f.read_bytes())
        df = real_fetch(symbol, days=days, bars=bars, complete_only=complete_only)
        f.write_bytes(pickle.dumps(df))
        return df
    bot.fetch_bars = cached_fetch

    real_predict = bot.ml_predict

    def cached_predict(symbol, sym_id=None):
        f = cache_dir / f'ml_{symbol}.pkl'
        if f.exists():
            return pickle.loads(f.read_bytes())
        out = real_predict(symbol, sym_id)
        f.write_bytes(pickle.dumps(out))
        return out
    bot.ml_predict = cached_predict

    # ── what this test changes ──
    wl = cand.get('watchlist')
    if wl:
        bot.WATCHLIST = list(wl)
        bot.SCAN_UNIVERSE = list(wl)
        bot.FALLBACK_WATCHLIST = list(wl)
        prev_load = bot.load_runtime_state

        def load_keep_watchlist():
            prev_load()
            bot.WATCHLIST = list(wl)
        bot.load_runtime_state = load_keep_watchlist

    drop = set(cand.get('drop_vetoes') or [])
    if drop:
        prev_signal = bot.combined_signal

        def signal_without(symbol, ml, tv):
            sig = prev_signal(symbol, ml, tv)
            veto = next((r for r in sig.get('reasons', []) if r.startswith('VETO:')), None)
            if sig['signal'] != 'BUY' and veto:
                left = [v for v in veto[5:].split('+') if v not in drop]
                conf = float(ml.get('confidence', 0.0))
                if not left and conf >= bot.ML_DECISION_THRESHOLD:
                    sig['signal'] = 'BUY'
                    sig['score'] = round(conf, 3)
                    sig['reasons'] = sig['reasons'] + ['SHADOW:VETO_DROPPED']
            return sig
        bot.combined_signal = signal_without

    for k, v in (cand.get('settings') or {}).items():
        if not k.isupper() or not hasattr(bot, k):
            raise ValueError(f'[{name}] unknown setting {k}')
        setattr(bot, k, tuple(v) if isinstance(getattr(bot, k), tuple) else v)

    if cand.get('confidence_bar') is not None:
        apply_confidence_bar(bot, cand['confidence_bar'])

    # ── the simulated broker replaces Alpaca ──
    from shadow_lab.fake_broker import FakeBroker

    def last_price(sym):
        return float(bot.fetch_bars(sym, bars=4)['close'].iloc[-1])

    broker = FakeBroker(run_dir / 'broker.json', price_fn=last_price,
                        cost_bps=float(cfg.get('cost_bps_per_side', 5)),
                        start_cash=float(cfg.get('start_cash', 100_000)),
                        clock_client=bot.trade_client)
    bot.trade_client = broker
    bot.export_broker_orders = lambda *a, **k: None     # nothing to export from the simulator
    broker.save()

    # ── different exits (Dec 18 2026: Bot 0 can keep winners overnight) ──
    exits = cand.get('exits')
    keep_overnight = set
    if exits == 'bot0':
        from shadow_lab.bot0_exits import install
        keep_overnight = install(bot, broker, run_dir).carried_symbols
    elif exits:
        raise ValueError(f'[{name}] unknown exits {exits}')

    # ── run the engine ──
    sys.argv = ['shadow', '--mode', mode]
    bot.main()
    if mode == 'eod':
        if broker.state['positions']:                   # the engine skips its close once the market has
            bot.close_all_positions('EOD')               # shut; the lab ends the day flat, except
        carried = keep_overnight()                       # positions a test's own exits chose to carry
        for sym in list(broker.state['positions']):     # anything not on the watchlist too
            if sym in carried:
                continue
            broker.submit_order(type('R', (), {'symbol': sym, 'qty': broker.state['positions'][sym]['qty'],
                                               'side': 'sell'})())
        write_equity_row(run_dir, broker.equity(), last_price('SPY'), bot.now_et().strftime('%Y-%m-%d'))
    broker.save()
    print(f'[{name}] {mode} done - equity ${broker.equity():,.2f}, '
          f'{len(broker.state["closed"])} closed trades')


def write_equity_row(run_dir, equity, spy, today):
    f = run_dir / 'equity.csv'
    rows = list(csv.reader(open(f))) if f.exists() else [['date', 'equity', 'spy_close']]
    if rows[-1][0] == today:
        rows[-1] = [today, round(equity, 2), round(spy, 2)]
    else:
        rows.append([today, round(equity, 2), round(spy, 2)])
    csv.writer(open(f, 'w', newline='')).writerows(rows)


# ══════════════════════════════════════════════════════════════════════
# DRIVER
# ══════════════════════════════════════════════════════════════════════
def market_now():
    """(time in New York, is the market open?, is today a market day?) using the shadow keys, read-only."""
    import pytz
    now = datetime.now(pytz.timezone('America/New_York'))
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.requests import GetCalendarRequest
        c = TradingClient(os.environ['SHADOW_ALPACA_API_KEY'], os.environ['SHADOW_ALPACA_SECRET_KEY'], paper=True)
        is_open = bool(c.get_clock().is_open)
        today = now.date()
        days = c.get_calendar(GetCalendarRequest(start=today, end=today))
        return now, is_open, is_open or any(d.date == today for d in days)
    except Exception as e:
        print(f'clock check failed ({e}) - treating market as closed')
        return now, False, True             # unknown: still let the end-of-day run close positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['auto', 'scan', 'eod'], default='auto')
    ap.add_argument('--candidate')
    ap.add_argument('--cache-dir')
    a = ap.parse_args()
    cfg = load_config()

    if a.candidate:                                      # child process: one test
        cand = next(c for c in cfg['candidates'] if c['name'] == a.candidate)
        run_candidate(cand, a.mode, cfg, a.cache_dir)
        return

    mode = a.mode
    if mode == 'auto':
        now, is_open, trading_day = market_now()
        mode = pick_mode(now, is_open, trading_day)
        if mode is None:
            why = 'outside trading hours' if trading_day else 'market holiday or weekend'
            print(f'{now:%a %H:%M} ET - {why}, nothing to do')
            return
    cache = tempfile.mkdtemp(prefix='shadow_cache_')
    failed = []
    for cand in cfg['candidates']:
        if not cand.get('active', True):
            continue
        print(f'\n=== {cand["name"]} ({mode}) ===', flush=True)
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--candidate', cand['name'],
                            '--mode', mode, '--cache-dir', cache], cwd=ROOT)
        if r.returncode != 0:
            failed.append(cand['name'])
    shutil.rmtree(cache, ignore_errors=True)
    if failed:
        print(f'FAILED tests: {", ".join(failed)}')
        sys.exit(1)


if __name__ == '__main__':
    main()

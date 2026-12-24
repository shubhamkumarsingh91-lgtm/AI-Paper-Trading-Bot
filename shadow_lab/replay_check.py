"""TEMPORARY check (never on main): replays past days hourly through the lab with several bars.
Counts trades only. P&L here is NOT evidence: the model has already trained on these days.
Independent personal project, public market data, simulated money only."""
import os, sys, json, subprocess, tempfile, pickle, hashlib
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DAYS = ['2026-12-16', '2026-12-17', '2026-12-18', '2026-12-21', '2026-12-22', '2026-12-23']
TIMES = ['09:46', '10:46', '11:46', '12:46', '13:46', '14:46', '15:55']
BARS = [None, 0.60, 0.58, 0.56]


def child(day, hm, bar, cache, raw):
    import pandas as pd
    from shadow_lab import run_shadow as rs
    name = 'replay-' + ('live' if bar is None else str(int(bar * 100)))
    d = rs.RUNS / name; d.mkdir(parents=True, exist_ok=True)
    k, s = os.environ['SHADOW_ALPACA_API_KEY'], os.environ['SHADOW_ALPACA_SECRET_KEY']
    os.environ.update(STATE_DIR=str(d), ALPACA_API_KEY=k, ALPACA_SECRET_KEY=s, DRY_RUN='1',
                      DAYTRADE100_ALPACA_API_KEY=k, DAYTRADE100_ALPACA_SECRET_KEY=s)
    os.chdir(ROOT)
    import ai_trading_bot as bot
    import daytrade100
    asof = pd.Timestamp(f'{day} {hm}', tz='America/New_York')
    orig = bot.fetch_bars

    def fetch(symbol, days=None, bars=550, complete_only=False):
        f = Path(raw) / (hashlib.md5(repr((symbol, days)).encode()).hexdigest() + '.pkl')
        if f.exists():
            df = pickle.loads(f.read_bytes())
        else:
            df = orig(symbol, days=days, bars=1500)
            f.write_bytes(pickle.dumps(df))
        if df is None or not len(df):
            return df
        ix = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.DatetimeIndex(df['timestamp'])
        ix = ix.tz_localize('UTC') if ix.tz is None else ix
        cut = asof - pd.Timedelta(minutes=15) if complete_only else asof
        out = df[ix <= cut]
        return out if days else out.tail(bars)
    bot.fetch_bars = fetch
    bot.now_et = lambda: asof.to_pydatetime()
    bot.trade_client = SimpleNamespace(get_clock=lambda: SimpleNamespace(is_open=True))
    cand = {'name': name}
    if bar is not None:
        cand['confidence_bar'] = bar
    rs.run_candidate(cand, 'eod' if hm == '15:55' else 'scan', rs.load_config(), cache)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        child(sys.argv[1], sys.argv[2], None if sys.argv[3] == 'live' else float(sys.argv[3]), sys.argv[4], sys.argv[5])
        sys.exit()
    raw = tempfile.mkdtemp(); table = {}
    for day in DAYS:
        for hm in TIMES:
            cache = tempfile.mkdtemp()
            for bar in BARS:
                r = subprocess.run([sys.executable, __file__, day, hm, 'live' if bar is None else str(bar), cache, raw],
                                   capture_output=True, text=True)
                if r.returncode or (day == DAYS[0] and hm == TIMES[1]):
                    print(day, hm, bar, 'rc', r.returncode, (r.stdout + r.stderr)[-2500:], flush=True)
        for bar in BARS:
            n = 'live' if bar is None else str(int(bar * 100))
            b = ROOT / f'shadow_lab/runs/replay-{n}/broker.json'
            c = json.loads(b.read_text())['closed'] if b.exists() else []
            prev = sum(table.get(n, []))
            table.setdefault(n, []).append(len(c) - prev)
            print('COUNT', day, n, table[n][-1], [x['symbol'] for x in c[prev:]], flush=True)
    print('TRADES PER DAY', DAYS)
    for n, v in table.items():
        print('BAR', n, v, 'days with a trade:', sum(x > 0 for x in v), 'of', len(v))

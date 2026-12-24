# Shadow Lab

> **Disclaimer:** Independent personal project, not tied to any employer or agency. Paper and simulated money only, public market data only, no internal or personal data (no SSNs/PHI). Educational, not investment advice.

**Today's numbers: [SCORECARD.md](SCORECARD.md)**

## Why it exists

Every rule change on a live bot restarts its track record. Bot 1 changed so often that after seven weeks no version of it had more than a handful of trades, so nobody could tell whether any change helped. The Shadow Lab lets new ideas be tested **without touching the live bots**:

- The three live bots stay frozen and keep a clean scorecard.
- Each new idea runs as a *shadow test*: the real Bot 2 engine, with the same trained model as live Bot 2, on the same market days, with **one rule changed**.
- Shadow tests trade through a simulated broker that charges a trading cost on every buy and sell (0.05% a side by default). Alpaca paper fills every order at a perfect price, so this is a more honest preview of real money.
- **Low bar (Dec 24 2026):** the tests started buying at 58% model confidence (`"confidence_bar"` in `candidates.json`) instead of live Bot 2's bar (picked nightly, 66% now, and 68% in a falling market). At the live bar no test traded in its first three days, so nothing could be judged.
- **Pre-market bar check:** about an hour before the open, `tune_bar.py` looks at control-low-bar. No buy on the last market day: the bar drops 2 points. 20+ trades at this bar losing money on average after costs: it goes up 2 points. It stays between 54% and 68%, all tests move together, and every change is logged in `bar_history.csv`.
- Every test is compared with **control-low-bar**: Bot 2 with that same low bar and nothing else changed. A test only "wins" if it beats it after costs over 30+ trades each. A win was measured at the low bar, so check it at the live bar before moving it to a live bot.
- **control-bot2-copy** is still an exact copy of Bot 2, live bar included. It is now only the simulator check against the live account.

## Backtest vs shadow test

| | Backtest | Shadow test |
|---|---|---|
| Data | The past | Live market days, going forward |
| Risk of fooling yourself | High: the model may have learned from that same past | Low: nobody knows tomorrow's prices |
| Speed | Minutes | Weeks |

Both are used: backtest first, and only an idea that passes moves to the shadow lab. Only an idea that wins in the shadow lab moves to a live bot.

## What runs, and when

| File | Job |
|---|---|
| `candidates.json` | The list of tests. Add, pause (`"active": false`) or remove tests here |
| `run_shadow.py` | Runs every active test once |
| `fake_broker.py` | The simulated broker; no order ever reaches Alpaca |
| `tune_bar.py` | Pre-market check that moves the low bar by at most 2 points a day |
| `scorecard.py` | Builds `SCORECARD.md` for the 3 live bots + every test, including the real-money checklist |
| `runs/<test>/` | Each test's memory: `broker.json` (cash, positions, every closed trade), `equity.csv`, `trade_log.json` |
| `.github/workflows/shadow-lab.yml` | Runs the lab hourly (:45) during market hours, plus end of day at 3:55 pm New York |

Shadow tests check the market once an hour; the live bots check every 10 minutes. So the control copy trades less often than live Bot 2, but all tests share that same handicap, so comparisons between tests stay fair.

## Safety

- The simulated broker passes only one call to Alpaca, the read-only market clock. A unit test checks this.
- The lab writes only inside `shadow_lab/`. It reads the live bots' files but never changes them.
- It reads prices with the Regime-Sideways account's keys, which the regime bot uses only once a day, so the live day traders keep their own data limits.

## Not covered yet

- Bot 1's real stop orders are not simulated; shadow tests use Bot 2's exits (everything sold at the end of the day) unless a test sets `"exits"`.
- `"exits": "bot0"` (Dec 18 2026, `bot0_exits.py`): Bot 0 can keep winners overnight, sells on a 2-red-candle dip below the 9-candle average, and sells a carried stock that is below today's open at the first check. Rules and limits are in the file's header; hand-checked tests in `tests/test_bot0_exits.py`.
- Regime bot changes are not shadow-tested here; its existing shadow playbooks stay in `state/regime_shadow_log.csv`.

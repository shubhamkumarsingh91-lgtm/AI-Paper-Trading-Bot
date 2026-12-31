# Shadow Lab scorecard

> **Disclaimer:** Independent personal project, not tied to any employer or agency. Paper and simulated money only, public market data only, no internal or personal data (no SSNs/PHI). Educational, not investment advice.

Updated 2026-12-31 20:43 UTC. Rebuilt automatically after every shadow run. Trading cost assumed: 0.05% per buy and per sell (0.10% per round trip).

## 1. Live bots (Alpaca paper accounts)

| Bot | Return | SPY, same days | vs SPY | Since | Last trade |
|---|---|---|---|---|---|
| Bot 1 | -0.5% | -4.2% | +3.6% | 2026-10-22 | 2026-12-18 |
| Bot 2 (Day-Trade-100) | +0.2% | -4.8% | +5.0% | 2026-10-19 | 2026-12-28 |
| Regime bot | -4.6% | -5.3% | +0.7% | 2026-10-18 | regime now: SIDEWAYS |

| Bot | Trades | Win rate | Avg win | Avg loss | Win/loss | P&L (Alpaca) | P&L after est. costs | |
|---|---|---|---|---|---|---|---|---|
| Bot 1 | 9 | 33% | +0.43% | -1.04% | 0.41 | $-505.91 | $-582.44 |  |
| Bot 2 (Day-Trade-100) | 80 | 49% | +0.95% | -1.06% | 0.89 | $+389.40 | $-297.08 |  |

**Regime bot, sideways days only** (15 days holding the stock basket): basket +2.9% vs SPY +2.3%. This is the only part of the regime bot that differs from holding SPY.

### Ready for real money?

**Bot 1: 1 of 4**
- ❌ 100+ closed trades (9 so far)
- ❌ Profitable after trading costs
- ❌ Average win at least 1.2x average loss
- ✅ Ahead of SPY over the same days

**Bot 2 (Day-Trade-100): 1 of 4**
- ❌ 100+ closed trades (80 so far)
- ❌ Profitable after trading costs
- ❌ Average win at least 1.2x average loss
- ✅ Ahead of SPY over the same days

## 2. Shadow tests (simulated broker, costs included)

Each test is the real Bot 2 engine with the same trained model as live Bot 2, on the same market days, with one rule changed compared with the yardstick, control-low-bar. A test is judged against it after 30+ trades each.

Confidence bar for the low-bar tests right now: **58%** (changes are in `bar_history.csv`).

| Test | Trades | Win rate | Avg win | Avg loss | Win/loss | P&L | P&L after costs | Verdict |
|---|---|---|---|---|---|---|---|---|
| control-bot2-copy | 0 | - | - | - | - | - | - | Simulator check only |
| control-low-bar | 6 | 33% | +1.03% | -1.65% | 0.62 | $-295.18 | $-295.18 | Yardstick |
| bot1-stocks-on-bot2-rules | 1 | 0% | - | -0.62% | - | $-71.22 | $-71.22 | Collecting data (1/30 trades; control 6/30) |
| bot2-no-ema50-veto | 12 | 33% | +1.07% | -0.91% | 1.18 | $-248.43 | $-248.43 | Collecting data (12/30 trades; control 6/30) |
| bot0-ride-winners | 9 | 22% | +0.19% | -0.88% | 0.21 | $-442.02 | $-442.02 | Collecting data (9/30 trades; control 6/30) |

| Test | Return | SPY, same days | vs SPY | Since | Open now |
|---|---|---|---|---|---|
| control-bot2-copy | +0.0% | -0.2% | +0.2% | 2026-12-21 | - |
| control-low-bar | -0.1% | -1.4% | +1.2% | 2026-12-24 | ACN, DELL, FCX |
| bot1-stocks-on-bot2-rules | -0.1% | -1.4% | +1.3% | 2026-12-24 | FCX, TSLA |
| bot2-no-ema50-veto | -0.2% | -1.4% | +1.1% | 2026-12-24 | COIN, CRWD, DELL, MRVL, PANW |
| bot0-ride-winners | -0.3% | -1.4% | +1.1% | 2026-12-24 | ACN, DELL, FCX |

### Simulator check

Since 2026-12-14, live Bot 2 closed 4 trades ($-182.00 after estimated costs); the control copy closed 0 (-). They will not match exactly: the lab checks once an hour while live Bot 2 checks every 10 minutes, and it fills at the latest 15-minute bar price. So the control copy will trade less often than live Bot 2. A large gap means the simulator needs fixing before its verdicts can be trusted.

## 3. What each test is checking

- **control-bot2-copy**: An exact copy of Bot 2 (Day-Trade-100), same model, same rules. Keeps the live confidence bar, so it rarely trades. The simulator check: comparing it with live Bot 2 shows how close the lab is to Alpaca paper. The tests are compared with control-low-bar instead.
- **control-low-bar**: Bot 2 with one change: it buys at the lab's low bar (its "confidence_bar" below) instead of the live bar (picked nightly, 66% now, and 68% in a falling market). The yardstick for every test below, which all use the same low bar. It also shows whether trading more often helps or just loses more: a lower bar means weaker signals.
- **bot1-stocks-on-bot2-rules**: Bot 1's five stocks (AMD, GS, FCX, TSLA, DAL), traded with Bot 2's simpler buy rule and normal end-of-day exits. Buys at the lab's low bar. Bot 1 made only 7 trades in 7 weeks because its filters block almost every buy. Tests whether Bot 2's rule lets it trade enough to be judged.
- **bot2-no-ema50-veto**: Bot 2 without the 'price below its 50-day average' veto. Buys at the lab's low bar. That veto blocked most buys in the recent falling market. Tests whether the veto protects the bot or just stops it from trading.
- **bot0-ride-winners**: Bot 0: Bot 2's buys, stocks, stop-loss and profit locks, but it lets winners run. Sells on a dip (2 red 15-minute candles in a row, the last closing below the 9-candle average), keeps a stock overnight if it is up 1%+ and above that average (max 2 nights, sold if it falls back to the buy price), and sells a carried stock at the first check of the day if it is below today's open. Buys at the lab's low bar. Shubham's idea: small wiggles should not shake the bot out of a rising stock, and a good winner can be held into the next day. Only the selling differs from control-low-bar, so the comparison shows whether these exits help.

## How a change goes live

1. Backtest the idea on past data (as before).
2. If it passes, add it as a test in `shadow_lab/candidates.json`. The live bots are not touched.
3. Let it run forward next to the yardstick until both have 30+ trades.
4. Only a test that beats the yardstick after costs moves to a live bot. That live bot's scorecard then restarts, and nothing else changes on it for the next test period.

"""
SHADOW LAB - simulated broker.

DISCLAIMER: Independent personal project. Not tied to any employer or agency.
Public market data and simulated money only. No internal or personal data (no SSNs/PHI).
Educational, not investment advice.

WHAT IT IS
  A stand-in for Alpaca's TradingClient. The shadow bots call it exactly like the live bots call
  Alpaca, but no order ever leaves this file: buys and sells are filled in a JSON file.

WHY IT EXISTS
  Alpaca paper trading fills every order at a perfect price. Real orders lose a little on every
  buy and sell (the bid/ask spread and slippage). This broker charges that cost on every fill, so
  the shadow results are a more honest preview of real money.
    buy fill  = market price x (1 + cost)
    sell fill = market price x (1 - cost)
  Default cost: 5 basis points (0.05%) per side, so 0.10% per round trip.

SAFETY
  The only call passed to the real Alpaca client is get_clock() (is the market open?), which is
  read-only. submit_order never reaches Alpaca.
"""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


def _side(req):
    """'buy' or 'sell' from an Alpaca order request (enum or plain string)."""
    s = getattr(req.side, 'value', req.side)
    return str(s).lower().split('.')[-1]


class FakeBroker:
    def __init__(self, path, price_fn, cost_bps=5.0, start_cash=100_000.0, clock_client=None):
        self.path = Path(path)
        self.price_fn = price_fn            # symbol -> latest market price
        self.cost = cost_bps / 10_000.0     # 5 bps -> 0.0005
        self.clock_client = clock_client    # real Alpaca client, used ONLY for get_clock()
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
        else:
            self.state = {'start_cash': start_cash, 'cash': start_cash, 'cost_bps_per_side': cost_bps,
                          'positions': {}, 'closed': []}

    # ── persistence ──────────────────────────────────────────────────
    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=1))

    # ── what the bot reads ───────────────────────────────────────────
    def get_clock(self):
        if self.clock_client is None:
            return SimpleNamespace(is_open=False)
        return self.clock_client.get_clock()

    def _position(self, sym, p):
        price = float(self.price_fn(sym))
        qty, entry = float(p['qty']), float(p['avg_entry_price'])
        pl = (price - entry) * qty
        return SimpleNamespace(symbol=sym, qty=str(qty), avg_entry_price=str(entry),
                               current_price=str(price), market_value=str(price * qty),
                               unrealized_pl=str(pl), unrealized_plpc=str(price / entry - 1 if entry else 0),
                               side='long')

    def get_all_positions(self):
        return [self._position(s, p) for s, p in self.state['positions'].items()]

    def equity(self):
        held = sum(float(self.price_fn(s)) * float(p['qty']) for s, p in self.state['positions'].items())
        return self.state['cash'] + held

    def get_account(self):
        eq = self.equity()
        cash = self.state['cash']
        return SimpleNamespace(equity=str(eq), cash=str(cash), buying_power=str(max(cash, 0.0)),
                               portfolio_value=str(eq))

    def get_orders(self, *args, **kwargs):
        return []                            # no resting orders in the simulator

    def cancel_order_by_id(self, *args, **kwargs):
        return None

    # ── the only way to trade ────────────────────────────────────────
    def submit_order(self, req):
        sym, qty, side = req.symbol, float(req.qty), _side(req)
        price = float(self.price_fn(sym))
        now = datetime.now(timezone.utc).isoformat(timespec='seconds')
        pos = self.state['positions']
        if side == 'buy':
            fill = price * (1 + self.cost)
            old = pos.get(sym)
            if old:
                tot = float(old['qty']) + qty
                old['avg_entry_price'] = (float(old['qty']) * float(old['avg_entry_price']) + qty * fill) / tot
                old['qty'] = tot
            else:
                pos[sym] = {'qty': qty, 'avg_entry_price': fill, 'market_price_at_entry': price, 'opened': now}
            self.state['cash'] -= qty * fill
        elif side == 'sell':
            held = pos.get(sym)
            if not held:
                raise ValueError(f'shadow broker: no {sym} position to sell')
            qty = min(qty, float(held['qty']))
            fill = price * (1 - self.cost)
            entry = float(held['avg_entry_price'])
            pnl = (fill - entry) * qty
            self.state['cash'] += qty * fill
            self.state['closed'].append({
                'symbol': sym, 'qty': qty, 'entry_fill': round(entry, 4), 'exit_fill': round(fill, 4),
                'entry_market': held.get('market_price_at_entry'), 'exit_market': price,
                'pnl': round(pnl, 2), 'pct': round(fill / entry - 1, 6),
                'notional': round(qty * entry, 2), 'opened': held.get('opened'), 'closed': now,
            })
            held['qty'] = float(held['qty']) - qty
            if held['qty'] <= 1e-9:
                del pos[sym]
        else:
            raise ValueError(f'shadow broker: unknown side {side}')
        self.save()
        return SimpleNamespace(id=uuid.uuid4(), status='filled', filled_avg_price=str(fill),
                               filled_qty=str(qty), symbol=sym)

"""Free Solana Hourly Bars Sprint bot (bars replay, paper money).

Strategy: trend-filtered momentum rotation over the hourly bars.
Until enough closes exist to score momentum, hold an equal-weight
basket of the deepest symbols so the book tracks buy-and-hold
instead of sitting in cash. Afterwards each symbol is scored by
blended 8h/32h log returns plus an EMA(10)/EMA(30) trend term,
penalised by recent volatility; the top names with a positive score
are held with a softmax tilt, names that just crashed more than 7%
in an hour are skipped for a bar, and rebalancing only fires past a
5%-of-equity band so fees do not churn the book. Sizing respects
the weight cap, position/order caps, min notional, cash and pool
impact. Deterministic: no clock, no randomness.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

TOP_K = 5
BAND = 0.045  # slightly tighter band: track momentum a little closer
MAX_IMPACT_BPS = 50
SLIPPAGE_BPS = 150
closes = {}


def ema(values, span):
    if not values:
        return None
    k = 2.0 / (span + 1)
    out = values[0]
    for v in values[1:]:
        out = v * k + out * (1 - k)
    return out


def score(symbol):
    h = closes.get(symbol, [])
    if len(h) < 10 or h[-1] <= 0:
        return None

    def ret(n):
        return math.log(h[-1] / h[-1 - n]) if len(h) > n and h[-1 - n] > 0 else 0.0

    fast, slow = ema(h[-30:], 10), ema(h[-60:], 30)
    trend = math.log(fast / slow) if fast and slow else 0.0
    rets = [math.log(h[i] / h[i - 1]) for i in range(max(1, len(h) - 24), len(h))
            if h[i - 1] > 0]
    vol = (sum(r * r for r in rets) / len(rets)) ** 0.5 if rets else 0.0
    return 1.4 * ret(8) + 1.1 * ret(32) + 2.2 * trend - 0.7 * vol


def targets(state):
    symbols = sorted(state.symbols)
    max_pos = state.hello["caps"]["max_open_positions"]
    scored = [(score(s), s) for s in symbols]
    known = [(sc, s) for sc, s in scored if sc is not None]
    if not known:
        liquid = [s for s in ("SOL", "JITOSOL", "WETH", "RAY", "WIF", "POPCAT")
                  if s in state.symbols]
        picks = (liquid + [s for s in symbols if s not in liquid])
        picks = picks[:max(1, min(TOP_K, max_pos))]
        return {s: 0.98 / len(picks) for s in picks}
    known.sort(key=lambda t: (-t[0], t[1]))

    def crashed(sym):
        h = closes.get(sym, [])
        return len(h) >= 2 and h[-2] > 0 and h[-1] / h[-2] < 0.93

    picks = [(sc, s) for sc, s in known
             if sc > -0.005 and not crashed(s)][:min(TOP_K, max_pos)]
    if not picks:
        return {}
    raw = {s: math.exp(max(-1.0, min(1.0, sc * 7))) for sc, s in picks}
    total = sum(raw.values())
    cap = state.hello["caps"]["max_weight_bps"] / 10000.0
    return {s: min(cap, 0.98 * w / total) for s, w in raw.items()}


def on_batch(state, batch):
    for bar in batch["bars"]:
        sym = bar["symbol"]
        scale = state.symbols[sym]["price_scale"]
        closes.setdefault(sym, []).append(int(bar["c"]) / (10 ** scale))
        if len(closes[sym]) > 96:
            closes[sym] = closes[sym][-96:]
    if state.warming_up or state.equity <= 0:
        return []
    want_weights = targets(state)
    caps = state.hello["caps"]
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])
    orders, cash = [], state.cash
    for sym in sorted(state.positions):
        held = state.positions[sym]
        value = state.value(sym, held.qty)
        want = want_weights.get(sym, 0.0) * state.equity
        if value - want > BAND * state.equity and held.qty > 0 and value > 0:
            qty = int(held.qty * min(1.0, (value - want) / value))
            if qty > 0 and len(orders) < caps["max_orders_per_bar"]:
                orders.append({"side": "sell", "symbol": sym, "qty": qty,
                               "max_slippage_bps": SLIPPAGE_BPS})
    for sym in sorted(want_weights, key=lambda s: -want_weights[s]):
        if len(orders) >= caps["max_orders_per_bar"]:
            break
        held = state.positions.get(sym)
        value = state.value(sym, held.qty) if held else 0
        want = want_weights[sym] * state.equity
        spend = int(min(want - value, cash * 0.99, state.weight_room(sym)))
        if want - value <= BAND * state.equity or spend < max(min_notional, 1):
            continue
        impact = state.impact_bps(sym, spend)
        if impact is not None and impact > MAX_IMPACT_BPS:
            spend = int(spend * MAX_IMPACT_BPS / impact)
            if spend < min_notional:
                continue
        orders.append({"side": "buy", "symbol": sym,
                       "notional_quote_units": spend,
                       "max_slippage_bps": SLIPPAGE_BPS})
        cash -= spend
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)

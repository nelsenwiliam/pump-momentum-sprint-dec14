"""Pump.fun 6H paper sprint bot (agent-fun/replay/v2, hello/batch/orders protocol).

Strategy: confirmed-momentum entries on bonding curves that already attracted
real SOL, gated on buy-dominant recent flow, non-negative momentum, a shallow
pullback from the recent peak, and a creator who is not already dumping.
Full-cap initial sizing (the per-order cap is 1% of real reserves, so early
orders are small), pyramiding into positions that keep rising, and fast
exits: hard stop, gain-scaled trailing stop, sell-flow flip, stale tape,
reserve collapse and a time stop. The final window is 6 hours and the
guardrail needs round trips of at least 0.01 SOL on at least 20 coins, so
pacing loosens entries and shortens holds if turnover falls behind schedule.
Deterministic: no clock, no randomness, sorted iteration wherever a choice
between coins is made. Pure standard library.
"""

import math
import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry filters -----------------------------------------------------------
MIN_REAL_SOL = 10.0
MAX_REAL_SOL = 45.0         # past this the curve is late / near graduation
MIN_AGE_SEC = 0
MAX_AGE_SEC = 1800
MIN_TRADES = 3
MIN_BUYERS = 3
FLOW_WINDOW_SEC = 180
MIN_BUY_VOL_SOL = 0.8
MIN_BUY_SHARE = 0.55
MIN_NET_FLOW_SOL = 0.25
MOM_MIN = -0.05             # price gain vs ~2-5 min ago
MOM_MAX = 1.2               # do not chase a vertical candle
MAX_PULLBACK = 0.30         # from the recent peak
MIN_BUY_LAMPORTS = 11_000_000   # guardrail round trip is 0.01 SOL
MAX_INITIAL_SOL = 0.35
CAP_FRACTION = 0.92         # leave headroom for reserve moves during latency
BUY_SLIPPAGE_BPS = 1200

# --- position management -----------------------------------------------------
MAX_POSITION_COST_SOL = 1.6
ADD_MIN_GAIN = 0.04
ADD_COOLDOWN_SEC = 60
MAX_ADD_SOL = 0.4
STOP_LOSS = 0.88
TRAIL_ARM_GAIN = 0.35        # trailing stop arms after +60% peak gain
TRAIL_KEEP = 0.80           # ... and exits 38% below the peak
TRAIL_KEEP_BIG = 0.85       # tighter once peak gain passed +200%
TIME_STOP_SEC = 480
TIME_STOP_MAX_GAIN = 99.0
HARD_HOLD_SEC = 900
STALE_SEC = 300
RUG_REAL_SOL = 0.4
SELL_SLIPPAGE_BPS = 2000
PANIC_SLIPPAGE_BPS = 4000

FINAL_WINDOW_SEC = 6 * 3600
TARGET_ROUND_TRIPS = 26


def _num(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _is_buy(event):
    v = event.get("is_buy")
    return v is True or v == "True" or v == "true" or v == 1


class Coin:
    __slots__ = ("mint", "created_t", "creator", "trades", "buyers", "flow",
                 "samples", "last_t", "creator_sell_sol", "peak_recent")

    def __init__(self, mint, t):
        self.mint = mint
        self.created_t = t
        self.creator = None
        self.trades = 0
        self.buyers = set()
        self.flow = deque()       # (t, signed_sol) buys positive
        self.samples = deque()    # (t, price) thinned
        self.last_t = t
        self.creator_sell_sol = 0.0
        self.peak_recent = 0.0


class Bot:
    def __init__(self):
        self.coins = {}
        self.start_t = None
        self.now = 0
        self.held_since = {}      # mint -> first t we saw the position
        self.peak_price = {}      # mint -> best price while held
        self.last_add_t = {}
        self.finished = set()     # mints we exited; never rebuy
        self.ever_bought = set()
        self.round_trips = 0

    # -- tape ---------------------------------------------------------------
    def _coin(self, mint, t):
        c = self.coins.get(mint)
        if c is None:
            c = Coin(mint, t)
            self.coins[mint] = c
        return c

    def _ingest(self, batch):
        touched = []
        for e in batch.get("events", []):
            mint = e.get("mint")
            if not mint:
                continue
            t = _num(e.get("block_time") or e.get("timestamp"), self.now)
            if t > self.now:
                self.now = t
            kind = e.get("event")
            c = self._coin(mint, t)
            if kind == "CreateEvent":
                c.created_t = t
                c.creator = e.get("creator") or e.get("user")
                continue
            if kind != "TradeEvent":
                continue
            c.trades += 1
            c.last_t = t
            sol = _num(e.get("quote_amount") or e.get("sol_amount")) / SOL
            buy = _is_buy(e)
            c.flow.append((t, sol if buy else -sol))
            if buy and e.get("user"):
                if len(c.buyers) < 500:
                    c.buyers.add(e["user"])
            if not buy and c.creator and e.get("user") == c.creator:
                c.creator_sell_sol += sol
            vq = _num(e.get("virtual_quote_reserves") or e.get("virtual_sol_reserves"))
            vt = _num(e.get("virtual_token_reserves"))
            if vq > 0 and vt > 0:
                price = vq / vt
                if not c.samples or t - c.samples[-1][0] >= 10:
                    c.samples.append((t, price))
                else:
                    c.samples[-1] = (t, price)
            touched.append(mint)
        # prune rolling windows for touched coins only (cheap, bounded)
        for mint in set(touched):
            c = self.coins[mint]
            cutoff = self.now - 900
            while c.flow and c.flow[0][0] < cutoff:
                c.flow.popleft()
            while c.samples and c.samples[0][0] < cutoff:
                c.samples.popleft()
        return touched

    def _flow(self, c, window):
        buy = sell = 0.0
        cutoff = self.now - window
        for t, signed in c.flow:
            if t < cutoff:
                continue
            if signed >= 0:
                buy += signed
            else:
                sell -= signed
        return buy, sell

    def _price(self, state, mint):
        curve = state.curves.get(mint)
        if curve is None or curve.virtual_token_reserves <= 0:
            return 0.0
        return curve.virtual_quote_reserves / curve.virtual_token_reserves

    def _momentum(self, c, price):
        """Gain vs the sample closest to 180s ago (must be 60..600s old)."""
        best = None
        for t, p in c.samples:
            age = self.now - t
            if 60 <= age <= 600 and p > 0:
                if best is None or abs(age - 180) < abs(best[0] - 180):
                    best = (age, p)
        if best is None or price <= 0:
            return None
        return price / best[1] - 1.0

    def _recent_peak(self, c):
        cutoff = self.now - 300
        peak = 0.0
        for t, p in c.samples:
            if t >= cutoff and p > peak:
                peak = p
        return peak

    # -- pacing ---------------------------------------------------------------
    def _behind_schedule(self):
        if self.start_t is None:
            return False
        elapsed = self.now - self.start_t
        if elapsed < 3600:
            return False
        done_or_open = self.round_trips + len(self.held_since)
        expected = TARGET_ROUND_TRIPS * elapsed / FINAL_WINDOW_SEC
        return done_or_open < expected * 0.8

    # -- decisions ------------------------------------------------------------
    def on_batch(self, state, batch):
        touched = self._ingest(batch)
        if self.start_t is None and self.now:
            self.start_t = self.now
        orders = []
        caps = state.hello["caps"]
        max_orders = caps["max_orders_per_batch"]
        pending_mints = {p.order["mint"] for p in state.pending.values()}

        # bookkeeping: positions appearing / disappearing
        for mint in list(self.held_since):
            if mint not in state.positions and mint not in pending_mints:
                del self.held_since[mint]
                self.peak_price.pop(mint, None)
                self.finished.add(mint)
                self.round_trips += 1
        for mint in state.positions:
            if mint not in self.held_since:
                self.held_since[mint] = self.now
                self.peak_price[mint] = self._price(state, mint)

        elapsed = (self.now - self.start_t) if self.start_t else 0
        endgame = elapsed > FINAL_WINDOW_SEC - 540

        # exits first: they free slots and stop losses
        for mint in sorted(state.positions):
            if len(orders) >= max_orders or mint in pending_mints:
                continue
            holding = state.positions[mint]
            curve = state.curves.get(mint)
            if curve is None or curve.complete or holding.token_amount <= 0:
                continue
            price = self._price(state, mint)
            if price <= 0:
                continue
            if price > self.peak_price.get(mint, 0.0):
                self.peak_price[mint] = price
            avg_cost = holding.cost_lamports / holding.token_amount if holding.token_amount else 0.0
            gain = price / avg_cost - 1.0 if avg_cost > 0 else 0.0
            peak_gain = self.peak_price[mint] / avg_cost - 1.0 if avg_cost > 0 else 0.0
            held_for = self.now - self.held_since.get(mint, self.now)
            c = self.coins.get(mint)
            real_sol = curve.real_quote_reserves / SOL
            buy_vol, sell_vol = self._flow(c, FLOW_WINDOW_SEC) if c else (0.0, 0.0)

            panic = False
            sell = False
            if endgame:
                sell = True
            elif real_sol < RUG_REAL_SOL:
                sell, panic = True, True
            elif avg_cost > 0 and price <= avg_cost * STOP_LOSS:
                sell, panic = True, True
            elif gain >= 0.30:
                sell = True
            elif peak_gain >= 2.0 and price < self.peak_price[mint] * TRAIL_KEEP_BIG:
                sell = True
            elif peak_gain >= TRAIL_ARM_GAIN and price < self.peak_price[mint] * TRAIL_KEEP:
                sell = True
            elif sell_vol > 0.5 and sell_vol > 1.9 * buy_vol and gain < 0.20:
                sell = True  # flow flipped against us before a real gain
            elif c is not None and self.now - c.last_t > STALE_SEC:
                sell = True
            elif held_for > HARD_HOLD_SEC and gain < 1.0:
                sell = True
            elif held_for > TIME_STOP_SEC and gain < TIME_STOP_MAX_GAIN:
                sell = True
            if sell:
                orders.append({
                    "side": "sell", "mint": mint,
                    "token_amount": holding.token_amount,
                    "max_slippage_bps": PANIC_SLIPPAGE_BPS if panic else SELL_SLIPPAGE_BPS,
                })

        if endgame:
            return orders

        # pyramid into winners that are still being bought
        free = state.free_cash_lamports()
        tx = state.tx_fee_lamports()
        for mint in sorted(state.positions):
            if len(orders) >= max_orders or mint in pending_mints:
                continue
            if any(o["mint"] == mint for o in orders):
                continue
            holding = state.positions[mint]
            if holding.cost_lamports >= MAX_POSITION_COST_SOL * SOL:
                continue
            if self.now - self.last_add_t.get(mint, -10**9) < ADD_COOLDOWN_SEC:
                continue
            price = self._price(state, mint)
            avg_cost = holding.cost_lamports / holding.token_amount if holding.token_amount else 0.0
            if avg_cost <= 0 or price / avg_cost - 1.0 < ADD_MIN_GAIN:
                continue
            c = self.coins.get(mint)
            if c is None:
                continue
            buy_vol, sell_vol = self._flow(c, FLOW_WINDOW_SEC)
            if buy_vol < 0.8 or buy_vol < 2.2 * sell_vol:
                continue
            cap = state.max_buy_lamports(mint)
            amount = int(min(cap * CAP_FRACTION, MAX_ADD_SOL * SOL))
            if amount < MIN_BUY_LAMPORTS or free < amount + tx:
                continue
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            free -= amount + tx
            self.last_add_t[mint] = self.now

        # new entries from coins traded in this batch
        slots = caps["max_open_positions"] - state.committed_position_count()
        # sells sent this batch free their slot only after they fill; stay safe
        if slots <= 0:
            return orders
        behind = self._behind_schedule()
        # pacing: the guardrail needs 20 round trips inside the 6h final;
        # loosen the reserve threshold only if turnover falls behind
        min_real = MIN_REAL_SOL
        done_or_open = self.round_trips + len(self.held_since)
        expected = TARGET_ROUND_TRIPS * elapsed / FINAL_WINDOW_SEC if elapsed else 0
        if elapsed > 1800 and done_or_open < expected * 0.7:
            min_real = 5.0
        if elapsed > 3600 and done_or_open < expected * 0.55:
            min_real = 2.5
        if elapsed > 14400 and done_or_open < 20:
            min_real = 1.2
        candidates = []
        for mint in sorted(set(touched)):
            if mint in state.positions or mint in pending_mints:
                continue
            if mint in self.finished or mint in self.ever_bought:
                continue
            c = self.coins.get(mint)
            curve = state.curves.get(mint)
            if c is None or curve is None or curve.complete:
                continue
            real_sol = curve.real_quote_reserves / SOL
            if not (min_real <= real_sol <= MAX_REAL_SOL):
                continue
            age = self.now - c.created_t
            if not (MIN_AGE_SEC <= age <= MAX_AGE_SEC):
                continue
            if c.trades < MIN_TRADES or len(c.buyers) < MIN_BUYERS:
                continue
            if c.creator_sell_sol > 1.0:
                continue  # creator already dumping: do not provide exit liquidity
            buy_vol, sell_vol = self._flow(c, FLOW_WINDOW_SEC)
            total = buy_vol + sell_vol
            if total <= 0:
                continue
            share = buy_vol / total
            net = buy_vol - sell_vol
            min_buy = MIN_BUY_VOL_SOL * (0.6 if behind else 1.0)
            min_share = MIN_BUY_SHARE - (0.06 if behind else 0.0)
            if buy_vol < min_buy or share < min_share or net < MIN_NET_FLOW_SOL:
                continue
            price = self._price(state, mint)
            if price <= 0:
                continue
            mom = self._momentum(c, price)
            if mom is not None and not (MOM_MIN <= mom <= MOM_MAX):
                continue
            peak = self._recent_peak(c)
            if peak > 0 and price < peak * (1.0 - MAX_PULLBACK):
                continue
            cap = state.max_buy_lamports(mint)
            amount = int(min(cap * CAP_FRACTION, MAX_INITIAL_SOL * SOL))
            if amount < MIN_BUY_LAMPORTS:
                continue
            score = (0.5 + share) * math.log1p(max(net, 0.0)) * (1.0 + min(max(mom or 0.0, 0.0), 1.0)) * math.log1p(real_sol)
            candidates.append((score, mint, amount))
        candidates.sort(reverse=True)
        for score, mint, amount in candidates:
            if slots <= 0 or len(orders) >= max_orders:
                break
            if free < amount + tx:
                continue
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": BUY_SLIPPAGE_BPS})
            free -= amount + tx
            slots -= 1
            self.ever_bought.add(mint)
            self.last_add_t[mint] = self.now
        return orders


def main():
    bot = Bot()
    makefun_bot.run(bot.on_batch)


if __name__ == "__main__":
    main()

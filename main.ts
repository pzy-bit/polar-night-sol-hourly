// Polar Night: breadth-aware trend rotation for hourly Solana bars.
// Every 3 bars it ranks the universe by volatility-scaled 12h/24h log
// returns, keeps only names trading above their slow EMA, and holds the
// strongest three with inverse-volatility weights. When market breadth
// turns negative it shrinks exposure instead of riding the drawdown, and
// any position 6% under its cost is cut immediately. Rebalances are
// skipped when the target barely moved, to avoid paying fees for noise.
import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, OrderInput } from './vendor/makefun-bars.ts';

const REBALANCE_EVERY = 3;
const MAX_NAMES = 3;
const WEIGHT_CAP = 0.24;
const STOP_LOSS = 0.06;
const MIN_TRADE_FRAC = 0.012;

interface Series {
  closes: number[];
  emaFast: number;
  emaSlow: number;
}

const series = new Map<string, Series>();
let lastRebalance = -100;

function ingest(state: BarsState): void {
  for (const [symbol, bar] of state.latest) {
    const info = state.symbols.get(symbol);
    if (!info) continue;
    const close = Number(BigInt(bar.c)) / 10 ** info.price_scale;
    if (!(close > 0)) continue;
    let s = series.get(symbol);
    if (!s) {
      s = { closes: [], emaFast: close, emaSlow: close };
      series.set(symbol, s);
    }
    if (s.closes.length > 0 && state.seq === lastSeenSeq) continue;
    s.closes.push(close);
    if (s.closes.length > 96) s.closes.shift();
    s.emaFast += (close - s.emaFast) * (2 / 13);
    s.emaSlow += (close - s.emaSlow) * (2 / 37);
  }
  lastSeenSeq = state.seq;
}
let lastSeenSeq = -1;

function logRet(closes: number[], hours: number): number {
  const n = closes.length;
  if (n <= hours) return 0;
  return Math.log(closes[n - 1]! / closes[n - 1 - hours]!);
}

function hourlyVol(closes: number[]): number {
  const n = closes.length;
  const from = Math.max(1, n - 24);
  let sum = 0;
  let sq = 0;
  let count = 0;
  for (let i = from; i < n; i++) {
    const r = Math.log(closes[i]! / closes[i - 1]!);
    sum += r;
    sq += r * r;
    count++;
  }
  if (count < 4) return 0.02;
  const mean = sum / count;
  const variance = Math.max(sq / count - mean * mean, 1e-8);
  return Math.sqrt(variance);
}

interface Candidate {
  symbol: string;
  score: number;
  vol: number;
  ret24: number;
}

function rankUniverse(): Candidate[] {
  const out: Candidate[] = [];
  for (const [symbol, s] of series) {
    if (s.closes.length < 25) continue;
    const vol = hourlyVol(s.closes);
    const ret12 = logRet(s.closes, 12);
    const ret24 = logRet(s.closes, 24);
    const trendGap = Math.log(s.emaFast / s.emaSlow);
    // Reward steady climbs, penalise one-bar spikes via the vol divisor.
    const score = (0.55 * ret12 + 0.45 * ret24) / (vol * Math.sqrt(24) + 0.01) + 6 * trendGap;
    out.push({ symbol, score, vol, ret24 });
  }
  return out.sort((a, b) => b.score - a.score);
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

await runBars({
  onBatch(state) {
    ingest(state);
    if (state.warmingUp) return [];
    const orders: OrderInput[] = [];
    const equity = Number(state.equity);

    // Hard stop first: cut anything 6% under water, whatever the schedule.
    const stopped = new Set<string>();
    for (const [symbol, pos] of state.positions) {
      const worth = Number(state.value(symbol, pos.qty));
      const cost = Number(pos.cost);
      if (cost > 0 && worth < cost * (1 - STOP_LOSS)) {
        orders.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: 300 });
        stopped.add(symbol);
      }
    }

    const due = state.seq - lastRebalance >= REBALANCE_EVERY;
    const haveHistory = [...series.values()].some((s) => s.closes.length >= 25);
    if (!due || !haveHistory) return orders;
    lastRebalance = state.seq;

    const ranked = rankUniverse();
    if (ranked.length === 0) return orders;
    const breadth = median(ranked.map((c) => c.ret24));

    // Exposure follows breadth: full in a rising tape, half in a falling
    // one, so the bot can beat buy-and-hold on both sides of the market.
    const exposure = breadth > 0.01 ? 0.72 : breadth > -0.02 ? 0.48 : 0.26;
    const picks = ranked
      .filter((c) => c.score > 0 && !stopped.has(c.symbol))
      .slice(0, MAX_NAMES);

    const targets = new Map<string, number>();
    if (picks.length > 0) {
      const invVol = picks.map((c) => 1 / (c.vol + 0.004));
      const totalInv = invVol.reduce((a, b) => a + b, 0);
      picks.forEach((c, i) => {
        const w = Math.min(WEIGHT_CAP, (exposure * invVol[i]!) / totalInv);
        targets.set(c.symbol, w * equity);
      });
    }

    // Sell down anything above target (or no longer picked) first; buys
    // are sized from cash on hand because sell proceeds land next bar.
    for (const [symbol, pos] of state.positions) {
      if (stopped.has(symbol)) continue;
      const worth = Number(state.value(symbol, pos.qty));
      const target = targets.get(symbol) ?? 0;
      if (worth - target > MIN_TRADE_FRAC * equity) {
        const frac = Math.min(1, (worth - target) / worth);
        const qty = frac >= 0.999 ? pos.qty : BigInt(Math.floor(Number(pos.qty) * frac));
        if (qty > 0n) orders.push({ side: 'sell', symbol, qty, max_slippage_bps: 200 });
      }
    }

    let cashLeft = Number(state.cash);
    for (const [symbol, target] of targets) {
      const held = state.positions.get(symbol);
      const worth = held ? Number(state.value(symbol, held.qty)) : 0;
      const need = target - worth;
      if (need <= MIN_TRADE_FRAC * equity) continue;
      const room = Number(state.weightRoom(symbol));
      const spend = Math.min(need, room, cashLeft * 0.98);
      if (spend < 2_000_000) continue; // stay above the 1 USDC minimum
      const impact = state.impactBps(symbol, BigInt(Math.floor(spend)));
      if (impact !== null && impact > 60n) continue; // pool too thin
      orders.push({
        side: 'buy',
        symbol,
        notional_quote_units: BigInt(Math.floor(spend)),
        max_slippage_bps: 250,
      });
      cashLeft -= spend;
    }

    return orders.slice(0, state.hello.caps.max_orders_per_bar);
  },
});

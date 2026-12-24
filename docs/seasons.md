# What 22 seasons taught

A gain is the difference in CE growth, in points, between two bots on the same days. Brackets hold its 95% interval; an interval that contains 0 is not certain. Opponents change between seasons, so scores of two seasons do not compare. The lessons begin with season 6, when we started to replay the best bots on new days. The code of every season's winner is in [`bots/seasons`](../bots/seasons), and the idea of every scored bot is in [`results/swarm.csv`](../results/swarm.csv).

## Estimating the value

- Lean the quotes toward the filter's estimate of the settlement value: `moodlean` +5.0 points [+2.7, +7.2] over `twodeep` (season 6).
- Do not read the last trade that empties a price level as a sign of direction: `quietlean` +3.5 points [+0.5, +6.4] (season 6).
- When one side of the book empties, do not keep the old mid price. With nine sample bots, `stackcure`, fixed, made +851%; `wealthprior` made +57% and was knocked out 3 times (season 14).
- On about 4% of days, the price opens 50 to 190 ticks from the true value. Raise the position limit up to 8 times and trade toward the true value: `runaway` +3.5 points [+1.4, +5.6] over `deepqueue` (season 21).

## Inventory

- Two strategies in one bot, each with its own inventory: `astra2-twinwake` +3.9 points [+0.9, +7.0] over `sounding` (season 6).
- The long book never quotes nearer than the short book and never takes against the short forecast: `onetop` +6.2 points [+4.0, +8.5], 4 changed lines (season 12).
- Charge the short inventory cost on the smoothed position (EMA), not the current one: `coast` +4.4 points [+2.4, +6.5]; it held on four bases (season 10).
- Let the holding cost grow with the day's volatility: `steepshort` +3.5 points [+0.7, +6.1] over `onetop` (season 13).
- Hold little at the open and open up once the estimate is accurate: `lateroom` +16.4 points [+6.6, +27.3] (season 14).
- With strong rivals at the table, hold less and quote nearer. `tightship` cut the position limit from 600 to 400 and nearly doubled the inventory skew: +6.6 points [+3.1, +10.1] (season 15).

## Width of the quotes

- Quote the short book nearer: width base 2.22 to 2.08, `narrowtrench` +4.3 points [+2.0, +6.7] (season 7); half-width 2.00 to 1.90, `narrows` +2.7 points [+0.7, +4.7] (season 11).
- Quote wider when the filter's volatility is high: `swell` +2.6 points [+0.3, +5.1] (season 7).
- Set each side's width from the rivals' queued size and the volatility: `statewidth` about +20 points [+9, +32] against strangers (season 13).
- Lean 0.25 tick toward the side the short forecast favours: `pushlean` +3.3 points [+0.9, +5.5] (season 20).
- A fixed average in place of the measured price impact: `pushwidth` +2.2 points [+0.6, +3.8] in 1,200 days. The cause is unclear (season 20).
- Alone at the book, quote like a monopolist. With nine sample bots, `alonewide` made +2,935.5% and `pricelimit` +1,214.9% (season 21).

## Short forecasts

- Feed the filter's two update amounts to the short regression: `astra1-surge` +3.7 points [+2.2, +5.2] over `moonwake` (season 10).
- Average two regressions; the smaller one forgets about three times faster: `astra1-twinwake` +4.0 points [+1.5, +6.4] (season 11).
- Fixed weights fitted on recorded markets for the slow regression: `keelstar` +5.7 points [+3.6, +7.6] (season 12).
- Learn from the day's own data, with an online regression that starts from the old weights: `dayridge` +32.2 points [+25.0, +40.1] over `longstate` against strangers (season 14).
- Take at 0.02 of profit, not 0.22, and let the long book follow the short forecast less: `evenship` +5.1 points [+3.1, +7.1] over `tightship` (season 15).
- Spend less CPU; it sets the order of action. 51 features cut to 22: `quicksight` +2.4 points [+0.2, +4.6] (season 12).

## Queue position

- Leave far orders in place. Bots that reposted every step were first in the queue at 23% of far levels; with orders kept, 87% to 90%. `deepslide` +3.1 points (error 1.0, 1,200 days) (season 21).
- Cap the position far orders can build. `deepqueue` had 9 knockout days in 1,200. `pricelimit` had none in the next 800: +3.0 points [+0.8, +5.3] over `pushwidth` (season 21).

## Moving other bots' quotes

- Many simple bots set their value as the open price plus the direction of every public trade. 1-lot orders push that value past the market; they then trade into the pusher's resting orders. `pulltape` made +92.2% over 900 days (season 16).
- Each push moves the mid about 1.5 ticks and back. Price in the swing: `turnlean` +7.9 points [+5.2, +10.7] over `turnprint` (season 16).
- Watch the price while pushing. On one day replayed 20 times, bots without the check were knocked out 7 times, with it 0 (season 16).
- Stop when someone else pushes; the push costs money and every strong bot shares the gain. Over `guardlean`: `coast90` +4.8 points [+2.3, +7.6], `ridepush` +6.0 [+3.0, +9.3] (season 17). Resting 180 steps, not 90: `restturn` +3.7 points [+1.1, +6.3] over `halfecho` (season 19).
- The followers' money is finite. Keep 0.8 tick of profit when taking: `fronthold` +3.0 points [+0.6, +5.3] over `burstrest` (season 17).
- After a push the price comes partly back. Correct the forecast at half strength: `halfecho` +6.3 points [+4.0, +8.8] over `fronthold` (season 18).
- Let someone else push first: `giveway` waits 6 to 75 steps at random. It gained 2.5 points [-0.7, +5.4] over `halfdials` in a new pool and 4.8 points [+0.7, +8.7] over the strongest outside bot (seasons 21 and 22).

## Testing

- About 1 point is noise: two bots with the same computation differed by -1.1 points [-3.1, +0.9] (season 10). The same bot on the same days can differ by 3 to 5 points (season 21).
- 40-day scores could not rank close bots (seasons 6 and 7). Boards grew to 120 days (season 8), then from 480 to 960 (season 19).
- Early-stopped paired tests are not proof: 2 gains held and 4 did not; `fairlong` went from +7.5 to -1.6 (season 12).
- A rising board is not progress: the best 120-day score rose from +33.6% to +36.9%, but none of those bots beat `onetop` on 300 new days (season 12).
- Group trials show errors 1.6 to 1.8 times too small; stacked good parameters keep 1/5 to 1/4 of their summed effects. Move each half a step: `halfstep` +2.5 points [+1.1, +3.9] (season 20).
- Single-trade accounts mislead; only full games on the same days count (season 22).

## Closed: measured and not worth it

- Capital brakes on both books: -4.7 and -3.1 points (season 7).
- More models in the filter: `noisemood` -0.2 points [-1.7, +1.3] (season 8).
- Forecasting further: `longshoal` -2.7 points [-5.1, -0.3] (season 11).
- New forecast methods, trees, more features (seasons 13 and 15).
- Bigger lots: `frontsize` -5.2 points [-8.6, -1.8] (season 18).
- Narrowing all quotes: -1.8 to -15.4 points on four bases (season 20).
- Stacked parameter tuning: no group above 0.3 points (season 21); about 60 changes to `giveway`, none better (season 22).

## Practising against one kind of rival

Up to season 13, the swarm played only its own strong bots. Against season 13 rivals, the champion rose from -23.2% in season 6 to +20.9% in season 13. Against strangers, bots written alone by 30 models, it fell from +149% in season 6 to +94% in season 11. Across 196 ideas tested on both tables, the two values were unrelated (rank correlation -0.11 [-0.25, +0.05]). The 58 ideas proven at home averaged +4.3 points there and -2.1 [-7.9, +4.1] against strangers. Once season 14 scored against strangers, learning from the day's data gained 32.2 points. No bot was best everywhere: in a mixed pool, `stackcure` made +230% with no strong bot at the table and +41% with three or more.

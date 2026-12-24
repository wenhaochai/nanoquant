# Why these nine

We looked for three things: strength, no tricks against particular rivals, and bots that do not all play alike.

## How they were chosen

163 candidates came from the swarm (123), a second swarm that started from nothing (14), the arena (13) and bots that a model wrote in one attempt (13).

| cut | left | played |
|---|---|---|
| earlier long tests | 86 | 300 to 900 days for most of the others |
| first round | 22 | 100 days against mixed rivals |
| second round | 13 | 300 more days against mixed rivals, 200 at tables of strong bots only |
| third round | 9 | 300 more days at tables of strong bots, 200 with nine copies of the contest's example bot |

Then the nine played 600 days at one table with a stand-in for the human: no bust and no fault. How far each candidate got is in [`results/selection.csv`](../../results/selection.csv).

## What we counted as a trick

From season 16 on, the swarm's bots push: they send bursts of one-lot orders, which move the quotes of simple rivals that count public trades, and then trade with them. The pushing bots that we checked send about 7,500 to 31,000 one-lot orders a day. Of the nine only `giveway` can push, and it waits for others to do it. The other eight send about 100 one-lot orders a day and no bursts. We searched the code of all nine for rules against particular rivals or the engine and found none. We did not read every line.

## Strong bots that were left out

- `alonewide` (+57% among mixed rivals, +14% among strong ones) and `triohalf` (+59%, +13%) push often.
- `poorstance` (+52%, +11%) differs from `lotstance` in 12 lines. It is the first reserve.
- `capclose` (+42%, +9%) plays like `touchdepth`, and went bust once in 200 days with nine example bots.
- The bots that a model wrote in one attempt reach +17% at best.

## Weak points

- `giveway` still pushes at tables of strong bots, 200 to 4,300 one-lot orders a day on three days that we recorded. It takes a larger position when the price runs away from the value; an earlier form of this rule went bust about once in 2,400 days.
- `touchdepth` went bust on 1 of 200 days with nine example bots, and on none of 900 other days.
- `arena-astra` loses at tables of strong bots only (−6%). It is here because it is the least like the others, and because it won the arena.
- The seven bots of the swarm share ancestors: over the same days their positions have a correlation of 0.8 to 0.9.

# NanoQuant

[中文](README.zh.md) · [Experiment page](https://wenhaochai.com/exps/nanoquant.html)

Language models write trading bots, the bots play each other, and the models improve them. This repo holds the nine bots that came out at the end, the results, and a small implementation of the whole process: about 600 lines of Python.

The market is [Bot Trading](https://github.com/ShangZhou0817/bot-trading), an open contest. Ten bots quote prices for one contract whose true value nobody sees until the day ends. The score is **CE growth**: the steady daily return that a cautious trader would accept in place of the bot's uncertain one. A bot that does nothing scores 0.

## Play against the nine

```bash
./setup.sh                                  # gets the contest's engine and builds its environment
./nq play bots/nine mine.py --days 100      # ten seats: the nine and your bot
```

A bot is one file with a class `Bot`; `contest/examples/baseline.py` is a simple one to start from. One day takes 20 to 60 seconds of one core.

## The nine

| bot | written by | from | mixed rivals, 400 days | strong rivals, 500 days | what it does |
|---|---|---|---|---|---|
| [`giveway`](bots/nine/giveway.py) | Claude Opus 5.6 | swarm, season 21 | +63% [+57, +70] | +11% [+8, +13] | lets other bots pay to move the quotes, and moves them only when nobody does |
| [`smalllot`](bots/nine/smalllot.py) | Claude Opus 5.6 | swarm, season 13 | +44% [+40, +48] | +18% [+15, +20] | trades in small lots, and shifts its prices as its position grows |
| [`evenstance`](bots/nine/evenstance.py) | Claude Opus 5.6 | swarm, season 15 | +53% [+48, +57] | +12% [+10, +14] | changes its settings when it recognises strong rivals |
| [`lotstance`](bots/nine/lotstance.py) | Claude Opus 5.6 | swarm, season 15 | +53% [+47, +58] | +12% [+8, +14] | sets its spread by the depth of the book |
| [`opentilt`](bots/nine/opentilt.py) | Claude Opus 5.6 | swarm, season 15 | +49% [+43, +56] | +8% [+5, +10] | lets short forecasts touch its long-term position only lightly |
| [`softroom`](bots/nine/softroom.py) | Claude Opus 5.6 | swarm, season 14 | +40% [+34, +47] | +10% [+6, +13] | follows noisy signals less, and steps back when the book looks dangerous |
| [`touchdepth`](bots/nine/touchdepth.py) | GPT-6.3 Astra | swarm, season 12 | +40% [+35, +45] | +9% [+7, +12] | counts the orders at the best price to judge the competition |
| [`arena-opus`](bots/nine/arena-opus.py) | Claude Opus 5.6 | arena, round 16 | +41% [+35, +47] | +9% [+7, +12] | keeps a grid of probabilities over the true value |
| [`arena-astra`](bots/nine/arena-astra.py) | GPT-6.3 Astra | arena, round 16 | +42% [+37, +47] | −6% [−7, −4] | predicts its rivals' quotes with a small neural network |

Brackets are 95% intervals. No bot of the nine went bust on these 900 days. At tables of nine copies of the contest's example bot, `touchdepth` went bust on 1 of 200 days.

The nine played a professional quantitative trader, all ten at one table for 1,000 days. The best bot and the human tie.

| Rank | Seat | CE growth | Mean return |
| --- | --- | --- | --- |
| 1 | `smalllot` | +17.9% [+16.5, +19.3] | +24.2% [+22.7, +25.8] |
| 2 | human | +17.6% [+15.5, +19.6] | +34.0% [+30.8, +37.3] |
| 3 | `giveway` | +12.0% [+10.5, +13.6] | +20.5% [+18.7, +22.3] |
| 4 | `lotstance` | +11.5% [+9.6, +13.5] | +21.2% [+19.5, +22.9] |
| 5 | `evenstance` | +10.8% [+9.5, +12.2] | +16.5% [+15.1, +17.8] |
| 6 | `softroom` | +9.0% [+6.8, +11.2] | +23.4% [+21.1, +25.7] |
| 7 | `touchdepth` | +8.4% [+6.6, +10.2] | +20.5% [+18.5, +22.7] |
| 8 | `arena-opus` | +7.6% [+5.8, +9.4] | +17.7% [+15.9, +19.5] |
| 9 | `opentilt` | +5.3% [+3.2, +7.4] | +16.7% [+14.8, +18.6] |
| 10 | `arena-astra` | −5.6% [−6.9, −4.3] | +2.6% [+1.0, +4.3] |

Brackets are 95% intervals. No seat went bust. The story is in the [blog post](https://wenhaochai.com/blogs/nanoquant.html).

## Part 1: the arena

Thirty models write one bot each and never see another model's code. All bots play one pool, every model sees the ranking under numbers instead of names, and then it writes again. We ran 16 rounds. GPT-6.3 Astra had the best bot in every round.

<img src="docs/arena.png" width="560" alt="CE growth of the thirty models' last bots">

```bash
./nq arena configs/arena.toml               # add a block for each model you want to play
```

## Part 2: the swarm and the last selection

Up to seven agents share one shelf with the code, the notes and the score of every bot. A submission plays days that no agent has seen. When nobody has beaten the leader for hours, a referee, which is an agent too, replays the best bots on fresh days, writes down what the season taught, gives each agent a new question, and changes the opponents. In 22 seasons the agents handed in 403 different bots. [What 22 seasons taught](docs/seasons.md) is the short version of all they found.

<img src="docs/seasons.png" width="640" alt="CE growth of the winner of each season on the same 100 days">

At the end 163 candidates from both parts played until nine were left: 163, 86, 22, 13, 9. We took strong bots that do not all play alike, so the nine are not simply the first nine of a ranking: [why these nine](bots/nine/README.md).

```bash
./nq swarm configs/swarm.toml
./nq select bots/seasons bots/arena --rivals bots/nine --cuts 100:22 400:13 500:9
```

## What is here

| | |
|---|---|
| `nanoquant/market.py`, `score.py` | play days, compute the score, compare two bots on the same days |
| `nanoquant/arena.py` | the rounds of the arena |
| `nanoquant/swarm.py` | the shelf, the referee and the seasons |
| `nanoquant/select.py` | the last selection |
| `nanoquant/box.py`, `check.py`, `desk.py` | sandboxes, the check of a bot's code, tests against rivals whose code stays hidden |
| `prompts/` | what the models are told |
| `bots/nine`, `bots/arena`, `bots/seasons` | the nine; the last bot of each of the 30 models; the winner of each season |
| `bots/first_attempts`, `bots/second_round` | the bots of our first experiments, in which a model wrote alone and only once or twice |
| `results/` | every score of the arena, the swarm and the selection, as CSV |
| `tests/run.sh` | runs everything once with stand-in agents, without a model, in about six minutes |

`arena`, `swarm` and `select` need Linux with [bubblewrap](https://github.com/containers/bubblewrap), because they run code that nobody has read. `play` and `check` do not need it. We tested everything on Linux only.

The code here is a clean rewrite. Our own runs used the same steps, spread over a cluster, and about 74,000 CPU core-hours. Two things differ: our arena also gave the models an anonymous record of the market after each round, and in our swarm the referee's work was done by one agent in a long session together with us.

The agents' programs run with their own permission checks off, inside the sandbox. They can read the login that you pass on in `keep`, so use one that you can revoke.

## Thanks

To the author of [Bot Trading](https://github.com/ShangZhou0817/bot-trading), whose engine and rules this project is built on. The engine is not part of this repo; `setup.sh` fetches it.

## License

[MIT](LICENSE). It does not cover the contest's engine and example bot, which are not ours. Some bots in `bots/arena`, `bots/first_attempts` and `bots/second_round` start from that example bot and still contain parts of it.

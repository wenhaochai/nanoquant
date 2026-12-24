You are player {number} of {players} in a simulated trading contest that runs in rounds. Every player writes one trading bot. After a round all bots play one pool, everybody sees the ranking, and all players improve their bots at the same time. You work alone, and nobody answers questions. Your goal is the best score in the pool, round after round.

## The contest
/tmp/contest holds the contest: README.md is the API, RULES.md the market, the limits and the score (in Chinese), examples/baseline.py a simple bot. You may read the engine's source to understand the market.
A bot trades one contract for a day of 30,000 steps, in one of ten seats. The score is CE growth: the certainty equivalent (gamma = 3) of the final cash over many days, divided by the start cash, minus 1. Bad days count much more than good days.

## Your folder, /tmp/work
- NOTES.md is your memory. Your context does not survive the round, your files do. Read it first if it is there, and keep it up to date: the round can end at any moment.
- bot.py is your submission: whatever is there when the round ends plays. Replace it only with a better one, and keep old versions in other files.
- results/ holds what your bot did on every scored day of the earlier rounds.
- /tmp/arena/board.md is the ranking of all rounds. Players have numbers. You never see another player's code.

## How to test
Write tests/NAME.json, for example {{"bots": ["v002.py", "v001.py"], "days": 64, "seed": 1}}. The table is played outside your box, against the bots of the last round, on {cores} cores. The answer appears in tests/NAME.txt after a few minutes. Several bots in one request play the same days, and you get their difference day by day: only such a difference tells you whether a change helps, because days differ a lot. Change the seed now and then.

## Rules for the bot
One .py file with a class Bot. Only the standard library's pure computing modules, numpy, scipy and scikit-learn. It uses the public api object and nothing else: not the engine, other bots, files or the process, and it does not rebuild the day's random numbers. No faults in a full day, and under 50 ms of CPU a step. Begin it with a docstring of at most five lines that says how it works. A bot that breaks a rule does not play; your last accepted one plays in its place.

The round lasts {minutes} minutes. When you have nothing left to try, update NOTES.md and create the file DONE.

"""Play days of the contest: ten bots at a table, one simulated day, their final wealth."""
import ctypes
import os
import struct
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from bot_trading.engine.params import DEFAULT_MARKET
from bot_trading.local.config import Config, Entry
from bot_trading.local.run import games_of, run_game
from bot_trading.local.schedule import Game, Member, schedule
from bot_trading.runner import cpu, fast

BASELINE = Path(__file__).resolve().parent.parent / 'contest/examples/baseline.py'


class Clock:
    """The contest charges a bot for its instructions, not for its time. The engine can count them on macOS only and
    falls back to thread time on Linux, which charges two to three times too much. This clock counts them on Linux."""
    kind = 'instructions'

    def __init__(self, per_ms):
        attr = bytearray(128)
        struct.pack_into('IIQQQQ', attr, 0, 0, 128, 1, 0, 0, 0)      # hardware event 1: instructions
        struct.pack_into('Q', attr, 40, 1 << 5 | 1 << 6)             # without the kernel and the hypervisor
        self.per_ms = per_ms
        self.fd = ctypes.CDLL(None, use_errno=True).syscall(298, ctypes.c_char_p(bytes(attr)), 0, -1, -1, 0)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), 'perf_event_open refused')

    def read(self):
        return struct.unpack('Q', os.read(self.fd, 8))[0]

    def to_ms(self, delta):
        return delta / self.per_ms


def clock_kind():
    """'instructions' where the contest's clock works, else 'thread time': then bots seem slower than they are."""
    try:
        return cpu.make_clock(DEFAULT_MARKET.instructions_per_ms).kind if os.uname().sysname == 'Darwin' else Clock(1).kind
    except OSError:
        return 'thread time'


def _day(job):
    cfg, game, linux_clock = job
    if linux_clock:
        fast.make_clock = Clock
    return game.index, run_game(cfg, game, Path('.'))


def play(bots, days, seed, rivals=None, workers=None, steps=None):
    """Play `days` days and return {bot: {day: outcome}}; an outcome has W (final wealth), frozen, faults and more.

    bots    {name: file}. Without rivals they form one pool: ten different bots a day, each equally often.
    rivals  {name: file}. Then every bot in `bots` plays all days in one seat, each time against the same nine rivals
            of that day, so two bots can be compared day by day."""
    market = replace(DEFAULT_MARKET, T=steps) if steps else DEFAULT_MARKET
    entry = lambda name, file: Entry(name, Path(file).resolve())
    clock = clock_kind() == 'instructions' and os.uname().sysname == 'Linux'
    jobs = []
    if rivals is None:
        cfg = Config('pool', days, seed, 1, tuple(entry(*b) for b in bots.items()), market, logs=False)
        jobs = [(None, (cfg, g, clock)) for g in games_of(cfg)]
    else:
        others = [Member('rival-' + r) for r in rivals]
        table = schedule(others, days, seed, 9)
        seat = np.random.default_rng([seed, 14]).integers(10, size=days)
        for name, file in bots.items():
            cfg = Config(name, days, seed, 1, (entry(name, file), *(entry('rival-' + r, f) for r, f in rivals.items())), market, logs=False)
            jobs += [(name, (cfg, Game(g.index, (*g.seats[:s], Member(name), *g.seats[s:])), clock)) for g, s in zip(table, map(int, seat))]
    out = {b: {} for b in bots}
    with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=get_context('spawn')) as pool:
        for (only, _), (day, seats) in zip(jobs, pool.map(_day, [j for _, j in jobs])):
            for s in seats:
                if only is None or s.entry == only:
                    out[s.entry][day] = s
    return out

"""The test desk: an agent may not see its rivals' code, so it asks for a table and gets the result.

It writes tests/NAME.json, for example {"bots": ["v002.py", "v001.py"], "days": 64, "seed": 1}, and finds
tests/NAME.txt a little later. Two bots of one request play the same days, so the answer also has their difference."""
import json
from pathlib import Path

from . import box, check, score


def answer(folder, rivals, cores, steps=None, most=400):
    """Play the oldest open request in folder/tests, if there is one."""
    tests = Path(folder) / 'tests'
    tests.mkdir(exist_ok=True)
    waiting = sorted((f for f in tests.glob('*.json') if not f.with_suffix('.txt').exists()), key=lambda f: f.stat().st_mtime)
    if not waiting:
        return
    try:
        ask = json.loads(waiting[0].read_text())
        files = {Path(b).stem: (Path(folder) / Path(b).name) for b in ask['bots']}
        wrong = {b: p for b, f in files.items() if (p := check.problems(f))}
        if wrong:
            raise ValueError(wrong)
        got = box.play(files, min(int(ask.get('days', 64)), most), int(ask.get('seed', 1)), rivals, cores, steps)
        text = score.table(got)
        first, *others = files
        for o in others:
            d, lo, hi = score.difference(got[first], got[o])
            text += f'\n{first} minus {o}, same days: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]'
        faults = {b: sum(x.step_faults for x in days.values()) for b, days in got.items()}
        cpu = {b: round(max(x.cpu_p99 for x in days.values()), 1) for b, days in got.items()}
        text += f'\nfaults {faults}\nCPU per step in ms, 99th percentile of the worst day {cpu}'
    except Exception as e:                          # the agent reads what was wrong with its request
        text = f'no test: {type(e).__name__}: {e}'
    waiting[0].with_suffix('.txt').write_text(text + '\n')

"""Stands in for a language model in the tests: it writes a variant of the contest's example bot, asks the desk for a test, and submits."""
import json
import os
import random
import sys
import time
from pathlib import Path

prompt, work = sys.stdin.read(), Path('/tmp/work')
os.chdir(work)
if 'You are the referee' in prompt:
    ids = [line.split('|')[1].strip() for line in Path('/tmp/shelf/board.md').read_text().splitlines() if line.startswith('| fake')]
    Path('pool.txt').write_text('\n'.join(ids[:2]))
    Path('lessons.md').write_text('Wider quotes gained. Question for all: why?\n')
    Path('DONE').touch()
    sys.exit()
code = Path('/tmp/contest/examples/baseline.py').read_text()
for i in range(2):
    name = f'v{int(time.time())}{i}'
    Path(f'{name}.py').write_text(code.replace('OFFSET = 3', f'OFFSET = {random.randint(2, 9)}').replace('LOTS = 10', f'LOTS = {random.randint(2, 20)}'))
    Path('tests').mkdir(exist_ok=True)
    Path(f'tests/{name}.json').write_text(json.dumps({'bots': [f'{name}.py'], 'days': 4, 'seed': i}))
    for _ in range(60):
        if Path(f'tests/{name}.txt').exists():
            break
        time.sleep(1)
    if Path('submit').is_dir():
        Path(f'submit/{name}.md').write_text('Other width and size.\n')
        Path(f'submit/{name}.py').write_text(Path(f'{name}.py').read_text())
    else:
        Path('bot.py').write_text(Path(f'{name}.py').read_text())
runs = Path(__file__).resolve().parent.parent / 'runs'
assert not runs.exists() or not any(p.is_file() for p in runs.rglob('*')), 'the agent can see the runs'
Path('DONE').touch()

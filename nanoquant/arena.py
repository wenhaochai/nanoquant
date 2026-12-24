"""The arena: every model writes one bot, all bots play one pool, every model sees the result and writes again."""
import csv
import json
import secrets
import shutil
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import box, check, desk, score

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / 'contest/examples/baseline.py'


def write(player, number, run, cfg, rivals):
    """One model works on its bot for the round. Its folder stays from round to round, its context does not."""
    folder = run / 'players' / number / 'work'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'DONE').unlink(missing_ok=True)
    if not (folder / 'bot.py').exists():
        shutil.copy(BASELINE, folder / 'bot.py')
    prompt = (ROOT / 'prompts/arena.md').read_text().format(number=number, minutes=cfg['minutes'], cores=cfg['cores'], players=len(cfg['players']))
    tick = lambda: desk.answer(folder, rivals, cfg['cores'], cfg.get('steps'))
    box.work(player['command'], folder, prompt, 60 * cfg['minutes'], {'/tmp/arena': run / 'public'}, player.get('keep', ()), tick)


def accept(number, run, bots, last, cfg):
    """The bot of this round, or the player's last accepted one if the new one breaks a rule or fails a full day."""
    new, old = run / 'players' / number / 'work/bot.py', last / f'{number}.py' if last else BASELINE
    why = check.problems(new)
    if not why:
        day = box.play({number: new}, 3, 1, {f'b{i}': BASELINE for i in range(9)}, 3, cfg.get('steps'))[number].values()
        why = [f'{o.step_faults} faults, frozen: {o.frozen}' for o in day if o.step_faults or o.frozen]
    shutil.copy(old if why else new, bots / f'{number}.py')
    return '; '.join(why)


def play_round(r, run, cfg):
    players = {f'p{i:02d}': p for i, p in enumerate(cfg['players'], 1)}      # the models see numbers, never names
    last = run / f'rounds/{r - 1:02d}/bots' if r > 1 else None
    rivals = {f.stem: f for f in sorted(last.glob('*.py'))} if last else {f'b{i}': BASELINE for i in range(9)}
    here = run / f'rounds/{r:02d}'
    bots = here / 'bots'
    bots.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(cfg.get('at_once', len(players))) as pool:
        list(pool.map(lambda n: write(players[n], n, run, cfg, {k: f for k, f in rivals.items() if k != n} if len(rivals) > 9 else rivals), players))
    refused = {n: accept(n, run, bots, last, cfg) for n in players}
    days = -(-cfg['days'] * len(players) // 10)                               # ten seats a day, `days` for every bot
    got = box.play({n: bots / f'{n}.py' for n in players}, days, secrets.randbelow(10**9), workers=cfg.get('workers'), steps=cfg.get('steps'))
    board = f'## Round {r}\n\n' + score.table(got) + '\n'
    public = run / 'public'
    (public / 'board.md').write_text(board + '\n' + ((public / 'board.md').read_text() if (public / 'board.md').exists() else ''))
    for n, outcomes in got.items():
        own = run / 'players' / n / 'work/results'
        own.mkdir(exist_ok=True)
        with open(own / f'round{r:02d}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['day', 'final wealth', 'bust', 'frozen', 'faults'])
            w.writerows([d, round(o.W), o.busted, o.frozen, o.step_faults] for d, o in sorted(outcomes.items()))
        if refused[n]:
            (own / f'round{r:02d}.txt').write_text(f'your bot did not play, your last accepted one did: {refused[n]}\n')
    rows = {n: dict(zip(('ce', 'low', 'high', 'busts'), map(float, score.score(o))), model=players[n]['name'], refused=refused[n]) for n, o in got.items()}
    (here / 'result.json').write_text(json.dumps(rows, indent=1))
    return rows


def main(config, run):
    box.HIDDEN.add(Path(run).resolve())
    cfg, run = tomllib.loads(Path(config).read_text()), Path(run)
    (run / 'public').mkdir(parents=True, exist_ok=True)
    if len(cfg['players']) < 10:
        print('fewer than ten players: some bots will sit at a table twice')
    for r in range(1, cfg['rounds'] + 1):
        done = run / f'rounds/{r:02d}/result.json'                            # a stopped run goes on with the next round
        rows = json.loads(done.read_text()) if done.exists() else play_round(r, run, cfg)
        print(f'round {r}:', ', '.join(f"{x['model']} {x['ce']:+.1f}%" for x in sorted(rows.values(), key=lambda x: -x['ce'])), flush=True)

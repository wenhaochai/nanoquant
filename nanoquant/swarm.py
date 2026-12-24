"""The swarm: agents that share one shelf of bots, and a referee that scores, ends seasons and opens new ones."""
import json
import random
import re
import secrets
import shutil
import threading
import time
import tomllib
from pathlib import Path

from . import box, check, desk, score

ROOT = Path(__file__).resolve().parent.parent


class Swarm:
    def __init__(self, config, run):
        self.cfg, self.run = tomllib.loads(Path(config).read_text()), Path(run)
        self.shelf = self.run / 'shelf'                  # what every agent sees: bots, notes, board, lessons
        self.results = self.run / 'results.jsonl'
        for d in ('shelf/bots', 'shelf/notes', 'agents', 'pool'):
            (self.run / d).mkdir(parents=True, exist_ok=True)
        if not (self.run / 'season.json').exists():
            for f in sorted(ROOT.glob(self.cfg['rivals'])):
                shutil.copy(f, self.run / 'pool' / f.name)
            self.open_season(1, 'The first season. Start from the bots of the pool that you find on the shelf, or from nothing.\n')
        self.board()

    # ---- seasons ----

    def season(self):
        return json.loads((self.run / 'season.json').read_text())

    def open_season(self, number, lessons):
        """New hidden days (the seed is never shown to an agent) and the lessons of the season before."""
        (self.run / 'season.json').write_text(json.dumps({'number': number, 'seed': secrets.randbelow(10**9), 'since': time.time()}))
        (self.shelf / 'lessons.md').write_text(f'# Season {number}\n\n{lessons}')

    def rows(self, number=None):
        rows = [json.loads(line) for line in self.results.read_text().splitlines()] if self.results.exists() else []
        return [r for r in rows if number in (None, r['season'])]

    def stalled(self):
        """True when nobody has beaten the leader for a while."""
        s, best, since = self.season(), -1e9, 0
        for r in self.rows(s['number']):
            if r.get('ce', -1e9) > best:
                best, since = r['ce'], r['time']
        return time.time() - max(since, s['since']) > 3600 * self.cfg['quiet_hours']

    def next_season(self):
        """Replay the leaders on fresh days, then let the referee agent write the lessons, one question for each agent
        and the bots that join the pool of opponents."""
        s, n = self.season(), self.cfg['leaders']
        leaders = [r['id'] for r in sorted((r for r in self.rows(s['number']) if 'ce' in r), key=lambda r: -r['ce'])[:n]]
        desk_folder = self.run / 'referee'
        desk_folder.mkdir(exist_ok=True)
        for f in ('lessons.md', 'pool.txt', 'DONE'):
            (desk_folder / f).unlink(missing_ok=True)
        if leaders:
            got = self.play({b: self.shelf / f'bots/{b}.py' for b in leaders}, self.cfg['replay_days'], secrets.randbelow(10**9))
            text = [score.table(got)] + ['{} minus {}: {:+.1f} [{:+.1f}, {:+.1f}]'.format(leaders[0], b, *score.difference(got[leaders[0]], got[b])) for b in leaders[1:]]
            (desk_folder / 'replay.md').write_text('\n'.join(text) + '\n')
        names = ', '.join(a['name'] for a in self.cfg['agents'])
        prompt = (ROOT / 'prompts/referee.md').read_text().format(season=s['number'], agents=names)
        box.work(self.cfg['referee']['command'], desk_folder, prompt, 3600, {'/tmp/shelf': self.shelf}, self.cfg['referee'].get('keep', ()))
        lessons = desk_folder / 'lessons.md'
        join = (desk_folder / 'pool.txt').read_text().split() if (desk_folder / 'pool.txt').exists() else leaders
        for b in join:
            if re.fullmatch(r'[\w.-]+', b) and (f := self.shelf / f'bots/{b}.py').exists():
                shutil.copy(f, self.run / 'pool')
        self.open_season(s['number'] + 1, lessons.read_text() if lessons.exists() else 'The referee left no lessons.\n')
        self.board()

    # ---- the referee's daily work ----

    def play(self, bots, days, seed):
        rivals = {f.stem: f for f in sorted((self.run / 'pool').glob('*.py')) if f.stem not in bots}
        return box.play(bots, days, seed, rivals, self.cfg.get('workers'), self.cfg.get('steps'))

    def judge(self, agent, file):
        """Score one submission on the hidden days of the season and put it on the shelf."""
        s, bot = self.season(), f'{agent}-{file.stem}'
        note = file.with_suffix('.md')
        row = {'id': bot, 'author': agent, 'season': s['number'], 'time': time.time(), 'idea': note.read_text().strip().split('\n')[0][:200] if note.exists() else ''}
        wrong = check.problems(file)
        if wrong:
            row['refused'] = '; '.join(wrong)[:300]
        else:
            code = self.shelf / f'bots/{bot}.py'
            shutil.copy(file, code)
            if note.exists():
                shutil.copy(note, self.shelf / f'notes/{bot}.md')
            days = self.play({bot: code}, self.cfg['days'], s['seed'])[bot]
            row.update(zip(('ce', 'low', 'high', 'busts'), map(float, score.score(days))))
        with open(self.results, 'a') as f:
            f.write(json.dumps(row) + '\n')
        self.board()
        print(bot, row.get('refused') or f"{row['ce']:+.1f}%", flush=True)

    def board(self):
        number = self.season()['number']
        rows = self.rows(number)
        lines = [f'# Season {number}', '', f"{self.cfg['days']} hidden days a bot, nine rivals a day from a pool of {len(list((self.run / 'pool').glob('*.py')))} bots.", '',
                 '| bot | CE growth | 95% interval | busts | idea |', '|---|---|---|---|---|']
        lines += [f"| {r['id']} | {r['ce']:+.1f}% | [{r['low']:+.1f}, {r['high']:+.1f}] | {r['busts']:.0f} | {r['idea']} |" for r in sorted((r for r in rows if 'ce' in r), key=lambda r: -r['ce'])]
        lines += [f"\nRefused: {r['id']}: {r['refused']}" for r in rows if 'refused' in r]
        (self.shelf / 'board.md').write_text('\n'.join(lines) + '\n')

    def referee(self):
        while not (self.run / 'STOP').exists():
            known = {r['id'] for r in self.rows()}
            new = [(f.stat().st_mtime, a['name'], f) for a in self.cfg['agents'] for f in (self.run / 'agents' / a['name'] / 'submit').glob('*.py') if f"{a['name']}-{f.stem}" not in known]
            if new:
                self.judge(*min(new)[1:])
            elif self.stalled() and self.season()['number'] < self.cfg['seasons']:
                self.next_season()
            elif self.stalled():
                (self.run / 'STOP').touch()
            else:
                time.sleep(5)

    # ---- the agents ----

    def work(self, agent):
        """One agent, session after session. A session starts with no memory except the files in its folder."""
        folder = self.run / 'agents' / agent['name']
        (folder / 'submit').mkdir(parents=True, exist_ok=True)
        prompt = (ROOT / 'prompts/swarm.md').read_text().format(name=agent['name'], cores=self.cfg['cores'], days=self.cfg['days'])
        practice = {f.stem: f for f in sorted(ROOT.glob(self.cfg['practice']))}
        tick = lambda: desk.answer(folder, practice, self.cfg['cores'], self.cfg.get('steps'))
        while not (self.run / 'STOP').exists():
            start = time.time()
            (folder / 'DONE').unlink(missing_ok=True)
            box.work(agent['command'], folder, prompt, 60 * self.cfg['session_minutes'], {'/tmp/shelf': self.shelf}, agent.get('keep', ()), lambda: tick() if not (self.run / 'STOP').exists() else (folder / 'DONE').touch())
            if time.time() - start < 30:
                time.sleep(random.uniform(20, 60))       # the agent's program failed at once: do not hammer it


def main(config, run):
    box.HIDDEN.add(Path(run).resolve())
    s = Swarm(config, run)
    for agent in s.cfg['agents']:
        threading.Thread(target=s.work, args=(agent,), daemon=True).start()
    s.referee()

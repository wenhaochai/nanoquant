import argparse
from pathlib import Path


def files(patterns):
    """Bot files, folders of bots or both, as {name: file}."""
    found = {}
    for p in map(Path, patterns):
        for f in sorted(p.glob('*.py')) if p.is_dir() else [p]:
            if f.stem in found:
                raise SystemExit(f'two bots have the name {f.stem}')
            found[f.stem] = f
    return found


def main():
    parser = argparse.ArgumentParser(prog='nq')
    sub = parser.add_subparsers(dest='do', required=True)
    p = sub.add_parser('play', help='bots play one pool, or each plays the same days against --rivals')
    p.add_argument('bots', nargs='+')
    p.add_argument('--rivals', nargs='+')
    p.add_argument('--days', type=int, default=20)
    p.add_argument('--seed', type=int, default=1)
    p = sub.add_parser('check', help='read the code of bots')
    p.add_argument('bots', nargs='+')
    p = sub.add_parser('select', help='cut many candidates down to a few')
    p.add_argument('bots', nargs='+')
    p.add_argument('--rivals', nargs='+', required=True)
    p.add_argument('--cuts', nargs='+', default=['100:22', '400:13', '500:9'], help='days:how many go on')
    for name in ('arena', 'swarm'):
        p = sub.add_parser(name)
        p.add_argument('config')
        p.add_argument('--run', default=f'runs/{name}', help='folder of the run; an old one goes on')
    for name in ('play', 'select'):
        sub.choices[name].add_argument('--workers', type=int, help='days at the same time (default: all cores)')
        sub.choices[name].add_argument('--steps', type=int, help='shorter days, for a quick look only')
    a = parser.parse_args()
    if a.do == 'check':
        from .check import problems
        for name, f in files(a.bots).items():
            print(name, problems(f) or 'ok')
    elif a.do == 'play':
        from . import market, score
        bots = files(a.bots)
        if len(bots) == 1 and not a.rivals:
            raise SystemExit('one bot alone has nobody to play against: give --rivals')
        print('CPU clock:', market.clock_kind())
        got = market.play(bots, a.days, a.seed, files(a.rivals) if a.rivals else None, a.workers, a.steps)
        print(score.table(got))
    elif a.do == 'select':
        from .select import alike, select
        print('\n' + alike(select(files(a.bots), files(a.rivals), [tuple(map(int, c.split(':'))) for c in a.cuts], a.workers, a.steps)))
    else:
        from importlib import import_module
        import_module(f'.{a.do}', __package__).main(a.config, a.run)


if __name__ == '__main__':
    main()

"""Two boxes (bubblewrap, Linux): one in which bots play, without a network, and one in which an agent works."""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
CONTEST = ROOT / 'contest'
HIDDEN = {ROOT / 'runs'}                 # hidden days, other players' folders and the pool: no agent may see them


def _box(write, read, net, chdir):
    """The machine read only, the home folder and the runs hidden, and only `write` writable."""
    python = Path(os.path.realpath(sys.executable)).parent.parent      # may lie in the home folder (uv)
    args = ['bwrap', '--die-with-parent', '--unshare-all', '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp', '--tmpfs', str(Path.home())]
    args += ['--share-net'] if net else []
    args += ['--ro-bind', str(python), str(python), '--ro-bind', str(ROOT), str(ROOT)]
    for folder in HIDDEN:
        args += ['--tmpfs', str(folder)] if folder.is_dir() else []
    for option, binds in (('--ro-bind', read), ('--bind', write)):
        for inside, outside in binds.items():
            args += [option, str(Path(outside).resolve()), str(inside)]
    return args + ['--chdir', str(chdir)]


def play(bots, days, seed, rivals=None, workers=None, steps=None):
    """market.play in a box without a network: strangers' code never runs outside it."""
    with tempfile.TemporaryDirectory(prefix='nq-') as tmp:
        tmp = Path(tmp)
        job = {'days': days, 'seed': seed, 'workers': workers, 'steps': steps, 'bots': {}, 'rivals': None if rivals is None else {}}
        for group, files in (('bots', bots), ('rivals', rivals or {})):
            (tmp / group).mkdir()
            for name, file in files.items():
                shutil.copy(file, tmp / group / f'{name}.py')
                job[group][name] = f'/tmp/job/{group}/{name}.py'
        (tmp / 'job.json').write_text(json.dumps(job))
        command = _box({'/tmp/job': tmp}, {}, False, ROOT) + [sys.executable, '-m', 'nanoquant.box', '/tmp/job/job.json']
        r = subprocess.run(command, capture_output=True, text=True, env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'PYTHONPATH': str(ROOT)})
        if r.returncode:
            raise RuntimeError(r.stderr[-2000:])
        return {b: {int(d): SimpleNamespace(**o) for d, o in x.items()} for b, x in json.loads((tmp / 'out.json').read_text()).items()}


def work(command, folder, prompt, seconds, shared=None, keep=(), tick=lambda: None):
    """Let a command-line agent work in `folder` (its /work) until it ends, writes DONE, or the time is up.

    command  for example ['claude', '-p', '--dangerously-skip-permissions']; the prompt goes to its standard input;
             {root} in it is the folder of this repo
    shared   {path in the box: folder} that it may read
    keep     files and folders of the home that the agent's own program needs, such as its login. The agent can read
             them, and your environment variables too, so use a login that you can revoke.
    tick     called every two seconds, for the tests that the agent asks for"""
    folder, command = Path(folder), [c.replace('{root}', str(ROOT)) for c in command]
    keep = {p: p for p in (Path(k).expanduser() for k in keep) if p.exists()}
    program = shutil.which(command[0])
    if program is None:
        raise FileNotFoundError(command[0])
    real = Path(os.path.realpath(program))
    box = _box({'/tmp/work': folder, **keep}, {'/tmp/contest': CONTEST, real.parent: real.parent, **(shared or {})}, True, '/tmp/work')
    with open(folder / 'agent.log', 'a') as log:
        p = subprocess.Popen(box + [str(real), *command[1:]], stdin=subprocess.PIPE, stdout=log, stderr=log, text=True, start_new_session=True)
        try:
            p.stdin.write(prompt)
            p.stdin.close()
        except BrokenPipeError:
            pass
        end = time.time() + seconds
        while p.poll() is None and time.time() < end and not (folder / 'DONE').exists():
            tick()
            time.sleep(2)
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    return p.returncode


if __name__ == '__main__':
    from dataclasses import asdict
    from . import market
    job = json.loads(Path(sys.argv[1]).read_text())
    out = market.play(**job)
    Path(sys.argv[1]).with_name('out.json').write_text(json.dumps({b: {d: asdict(o) for d, o in x.items()} for b, x in out.items()}))

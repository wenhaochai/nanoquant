"""Read a bot's code before it plays: which modules it imports, and whether it reaches for files, the process or the
engine. This stops accidents and the obvious tricks. It is no proof, so bots also play in a box, and we read them."""
import ast
from pathlib import Path

MODULES = set('''math cmath numpy scipy sklearn collections itertools functools bisect heapq random statistics
dataclasses typing __future__ enum array operator warnings'''.split())
NAMES = set('''open exec eval compile __import__ globals vars getattr setattr input breakpoint __builtins__
__file__'''.split())
READERS = {'load', 'loadtxt', 'genfromtxt', 'fromfile', 'memmap', 'ctypeslib'}


def problems(file):
    """A list of what is wrong with the bot; empty if it may play."""
    try:
        tree = ast.parse(Path(file).read_text())
    except (SyntaxError, ValueError, OSError) as e:
        return [f'cannot be read: {e}']
    found = []
    if not any(isinstance(n, ast.ClassDef) and n.name == 'Bot' for n in tree.body):
        found.append('there is no class Bot')
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            found += [f'line {n.lineno}: import {a.name}' for a in n.names if a.name.split('.')[0] not in MODULES]
        elif isinstance(n, ast.ImportFrom) and (n.module or '.').split('.')[0] not in MODULES:
            found.append(f'line {n.lineno}: import {n.module}')
        elif isinstance(n, ast.Name) and n.id in NAMES and not _own_variable(n, tree):
            found.append(f'line {n.lineno}: {n.id}')
        elif isinstance(n, ast.Attribute):
            own = isinstance(n.value, ast.Name) and n.value.id in ('self', 'cls')
            if n.attr.startswith('_') and not own or n.attr in READERS and not own:
                found.append(f'line {n.lineno}: .{n.attr}')
    return found


def _own_variable(name, tree):
    """getattr(self, 'x', default) with a fixed public name only reads the bot's own variable."""
    return name.id == 'getattr' and any(
        isinstance(c, ast.Call) and c.func is name and len(c.args) > 1 and isinstance(c.args[0], ast.Name) and c.args[0].id == 'self'
        and isinstance(c.args[1], ast.Constant) and not str(c.args[1].value).startswith('_') for c in ast.walk(tree))

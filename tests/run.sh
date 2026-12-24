#!/usr/bin/env bash
# Everything once, without a language model: a pool, the selection, an arena and a swarm with stand-in agents.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf runs/test && mkdir -p runs/test
./nq check bots/nine | tee runs/test/check.txt
! grep -v ' ok$' runs/test/check.txt
./nq play bots/nine contest/examples/baseline.py --days 4 --steps 1500
./nq select bots/nine --rivals bots/nine --cuts 4:5 6:3 --steps 1000 > runs/test/select.txt
./nq arena tests/arena.toml --run runs/test/arena
./nq swarm tests/swarm.toml --run runs/test/swarm
[ "$(ls runs/test/arena/rounds | wc -l)" = 2 ]
grep -q '^# Season 2' runs/test/swarm/shelf/lessons.md
! grep -h 'Error' runs/test/arena/players/*/work/agent.log runs/test/swarm/agents/*/agent.log
rm -rf runs/test
echo "all tests passed"

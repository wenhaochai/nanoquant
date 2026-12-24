#!/usr/bin/env bash
# Get the contest's engine at the version we used, and build its Python environment.
set -euo pipefail
cd "$(dirname "$0")"
[ -d contest ] || git clone https://github.com/ShangZhou0817/bot-trading.git contest
git -C contest checkout -q 84d0e45
./contest/setup_venv.sh
echo "ready: ./nq --help"

#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
exec uv run --locked --group notebook jupyter lab --ip=127.0.0.1 --ServerApp.root_dir="$PWD/notebooks" --LabApp.default_url=/lab/tree/01_omura.ipynb

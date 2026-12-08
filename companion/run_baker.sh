#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"

if [ ! -x "$DIR/ereader-baker-cli" ]; then
    echo "Building native Kokoro Nano multi-core baker engine..."
    make -C "$ROOT" companion
fi

exec python3 "$DIR/ereader_baker.py" "$@"

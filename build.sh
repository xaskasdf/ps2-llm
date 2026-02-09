#!/bin/bash
# Build PS2 LLM Demo using BIW Engine
set -e

export GAME_PROJECT="$(cd "$(dirname "$0")" && pwd)"
ENGINE_PATH="../ps2_biw_engine"

# Resolve relative engine path
if [ ! -d "$ENGINE_PATH" ]; then
    ENGINE_PATH="$GAME_PROJECT/../ps2_biw_engine"
fi

cd "$ENGINE_PATH" && ./build_game.sh

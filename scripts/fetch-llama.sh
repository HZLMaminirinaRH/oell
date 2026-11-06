#!/bin/sh
# Récupère llama.cpp AU COMMIT ÉPINGLÉ dans third_party/llama.cpp (clone minimal, sans historique).
# Utile en CI ou sur une machine qui n'a pas déjà une copie : sinon, export LLAMA_CPP_DIR=...
set -eu
cd "$(dirname "$0")/.."
SHA=$(tr -d '[:space:]' < third_party/LLAMA_CPP_COMMIT)
DIR=third_party/llama.cpp
if [ -d "$DIR/.git" ] && [ "$(git -C "$DIR" rev-parse HEAD 2>/dev/null)" = "$SHA" ]; then
  echo "llama.cpp déjà au commit $SHA"
  exit 0
fi
rm -rf "$DIR"
mkdir -p "$DIR"
git -C "$DIR" init -q
git -C "$DIR" remote add origin https://github.com/ggml-org/llama.cpp
git -C "$DIR" fetch -q --depth 1 origin "$SHA"
git -C "$DIR" checkout -q FETCH_HEAD
echo "llama.cpp au commit $(git -C "$DIR" rev-parse HEAD)"

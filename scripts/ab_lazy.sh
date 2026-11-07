#!/bin/sh
# Compare trois réglages de chargement des poids sur le VRAI modèle : mêmes questions, mêmes mesures.
# Chaque réglage fait deux tours dans la même conversation (le second montre la réutilisation du cache).
#
# Usage, depuis la racine du dépôt (après : cargo build -j4 --release --features llama --example chat) :
#   sh scripts/ab_lazy.sh ~/models/gemma-4-E4B-it-Q3_K_M.gguf > ~/ab.txt 2>&1
set -u
MODEL=${1:?usage : sh scripts/ab_lazy.sh MODELE.gguf [jetons_max]}
N=${2:-40}
BIN=./target/release/examples/chat
if [ ! -x "$BIN" ]; then
  echo "programme absent : cargo build -j4 --release --features llama --example chat"
  exit 1
fi
Q1="Explique en trois phrases pourquoi le ciel est bleu."
Q2="Et pourquoi les couchers de soleil sont-ils rouges ?"
for CFG in "--lazy auto --repack on" "--lazy on --repack on" "--lazy on --repack off"; do
  echo "################ réglage : $CFG"
  # shellcheck disable=SC2086
  "$BIN" "$MODEL" $CFG --max-new "$N" --prompt "$Q1" --prompt "$Q2" 2>&1
  echo
done
echo "################ terminé"

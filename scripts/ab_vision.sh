#!/bin/sh
# Mesure ce que coûte une image sur le VRAI modèle, selon le plafond de jetons par image.
# Chaque réglage : chargement du modèle, chargement du projecteur, un tour avec l'image.
#
# Usage, depuis la racine du dépôt (après : cargo build -j4 --release --features llama --example chat) :
#   sh scripts/ab_vision.sh ~/models/gemma-4-E4B-it-Q3_K_M.gguf ~/models/mmproj-F16.gguf /sdcard/Download/photo.jpg > ~/vision_ab.txt 2>&1
# L'image doit être un JPEG ou un PNG.
set -u
MODEL=${1:?usage : sh scripts/ab_vision.sh MODELE.gguf MMPROJ.gguf IMAGE.jpg [jetons_max]}
MMPROJ=${2:?usage : sh scripts/ab_vision.sh MODELE.gguf MMPROJ.gguf IMAGE.jpg [jetons_max]}
IMAGE=${3:?usage : sh scripts/ab_vision.sh MODELE.gguf MMPROJ.gguf IMAGE.jpg [jetons_max]}
N=${4:-60}
BIN=./target/release/examples/chat
if [ ! -x "$BIN" ]; then
  echo "programme absent : cargo build -j4 --release --features llama --example chat"
  exit 1
fi
for T in 70 140 280; do
  echo "################ plafond : $T jetons par image"
  "$BIN" "$MODEL" --mmproj "$MMPROJ" --image-tokens "$T" --image "$IMAGE" --max-new "$N" \
    --prompt "Décris cette image en deux phrases." 2>&1
  echo
done
echo "################ terminé"

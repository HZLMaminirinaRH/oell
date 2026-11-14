#!/bin/sh
# Mesure ce que coûte une image sur le VRAI modèle, selon le plafond de jetons par image.
# Chaque réglage : chargement du modèle, chargement du projecteur, un tour avec l'image.
#
# Usage, depuis la racine du dépôt (après : cargo build -j4 --release --features llama --example chat) :
#   sh scripts/ab_vision.sh ~/models/gemma-4-E4B-it-Q3_K_M.gguf ~/models/mmproj-F16.gguf "/sdcard/Download/ma photo.jpg" > ~/vision_ab.txt 2>&1
# L'image doit être un JPEG ou un PNG de 8 Mio au plus. Si son chemin contient des espaces, il FAUT
# le mettre entre guillemets.
set -u
USAGE='usage : sh scripts/ab_vision.sh MODELE.gguf MMPROJ.gguf "IMAGE.jpg" [jetons_max]'
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "$USAGE"
  echo "(arguments reçus : $#. Si le chemin de l'image contient des espaces, mettez-le entre guillemets.)"
  exit 1
fi
MODEL=$1
MMPROJ=$2
IMAGE=$3
N=${4:-60}
for F in "$MODEL" "$MMPROJ" "$IMAGE"; do
  if [ ! -f "$F" ]; then
    echo "fichier introuvable : $F"
    echo "$USAGE"
    exit 1
  fi
done
case "$N" in
  '' | *[!0-9]*)
    echo "jetons_max doit être un nombre, reçu : $N"
    echo "$USAGE"
    exit 1
    ;;
esac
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

#!/bin/sh
# Compare la résidence du projecteur multimodal sur le VRAI modèle : gardé en mémoire (resident) ou
# chargé à la demande puis libéré (demand). Même conversation dans les deux cas : image, question
# sans image, image. À regarder : RssAnon « après le projecteur » et entre les tours (≈ 300 Mo en
# demand, ≈ 1250 Mo en resident), durée des tours avec image, et la mention « projecteur chargé en … ms ».
#
# Usage, depuis la racine du dépôt (après : cargo build -j4 --release --features llama --example chat) :
#   sh scripts/ab_residency.sh ~/models/gemma-4-E4B-it-Q3_K_M.gguf ~/models/mmproj-F16.gguf "/sdcard/Download/ma photo.jpg" > ~/residence.txt 2>&1
# L'image doit être un JPEG ou un PNG de 8 Mio au plus ; entre guillemets si son chemin a des espaces.
set -u
USAGE='usage : sh scripts/ab_residency.sh MODELE.gguf MMPROJ.gguf "IMAGE.jpg" [jetons_max]'
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "$USAGE"
  echo "(arguments reçus : $#. Si le chemin de l'image contient des espaces, mettez-le entre guillemets.)"
  exit 1
fi
MODEL=$1
MMPROJ=$2
IMAGE=$3
N=${4:-40}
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
for MODE in resident demand; do
  echo "################ projecteur : $MODE"
  "$BIN" "$MODEL" --mmproj "$MMPROJ" --vision "$MODE" --image-tokens 140 --max-new "$N" \
    --image "$IMAGE" --prompt "Décris cette image en une phrase." \
    --prompt "Combien font 2 + 2 ?" \
    --image "$IMAGE" --prompt "Y a-t-il du texte dans cette image ?" 2>&1
  echo
done
echo "################ terminé"

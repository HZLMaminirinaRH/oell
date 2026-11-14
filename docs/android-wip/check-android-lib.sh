#!/bin/sh
# Contrôles de la bibliothèque Android produite par la CI (ou par cargo-ndk en local).
# Usage : sh scripts/check-android-lib.sh chemin/vers/liboell_core.so
# Variable : ANDROID_NDK_HOME (pour utiliser llvm-readelf / llvm-nm du NDK ; sinon readelf / nm).
set -eu
SO=${1:?usage : sh scripts/check-android-lib.sh liboell_core.so}
BIN=""
if [ -n "${ANDROID_NDK_HOME:-}" ]; then
  BIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/"
fi
READELF="${BIN}llvm-readelf"
NM="${BIN}llvm-nm"
[ -x "$READELF" ] || READELF=readelf
[ -x "$NM" ] || NM=nm
fail=0

echo "== taille =="
ls -l "$SO" | awk '{print $5 " octets"}'

echo "== dépendances dynamiques (NEEDED) =="
"$READELF" -d "$SO" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p' > "${TMPDIR:-/tmp}/oell_needed.txt"
sed 's/^/  /' "${TMPDIR:-/tmp}/oell_needed.txt"
if grep -qE '^lib(c\+\+_shared|omp|gomp|stdc\+\+)\.so' "${TMPDIR:-/tmp}/oell_needed.txt"; then
  echo "ERREUR : dépendance à une bibliothèque C++/OpenMP qui ne serait pas dans l'APK"
  fail=1
fi

echo "== symboles exportés =="
"$NM" -D --defined-only "$SO" | awk '$2=="T" {print $3}' > "${TMPDIR:-/tmp}/oell_syms.txt"
jni=$(grep -c '^Java_com_oell_engine_GGUFEngine_' "${TMPDIR:-/tmp}/oell_syms.txt" || true)
other=$(grep -vc '^Java_com_oell_engine_GGUFEngine_' "${TMPDIR:-/tmp}/oell_syms.txt" || true)
echo "  fonctions JNI : $jni (attendu 7) ; autres symboles exportés : $other (attendu 0)"
[ "$jni" -eq 7 ] || { echo "ERREUR : le nombre de fonctions JNI exportées n'est pas 7"; fail=1; }
if [ "$other" -ne 0 ]; then
  echo "ERREUR : symboles exportés inattendus :"
  grep -v '^Java_com_oell_engine_GGUFEngine_' "${TMPDIR:-/tmp}/oell_syms.txt" | head -10 | sed 's/^/  /'
  fail=1
fi

echo "== alignement des segments (16 Kio requis pour Android 15+) =="
"$READELF" -lW "$SO" | awk '$1=="LOAD" {print $NF}' | sort -u > "${TMPDIR:-/tmp}/oell_align.txt"
sed 's/^/  /' "${TMPDIR:-/tmp}/oell_align.txt"
if grep -qx '0x1000' "${TMPDIR:-/tmp}/oell_align.txt"; then
  echo "ERREUR : un segment est aligné sur 4 Kio seulement (ajouter -Wl,-z,max-page-size=16384)"
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "== ÉCHEC =="
  exit 1
fi
echo "== bibliothèque conforme =="

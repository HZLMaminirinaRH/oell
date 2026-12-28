#!/bin/sh
# Contrôles de la bibliothèque Android produite par la CI (ou par cargo-ndk en local).
# Usage : sh scripts/check-android-lib.sh chemin/vers/liboell_core.so
# Variable : ANDROID_NDK_HOME (pour utiliser llvm-readelf / llvm-nm du NDK ; sinon readelf / nm).
set -eu
SO=${1:?usage : sh scripts/check-android-lib.sh liboell_core.so}
TMP=${TMPDIR:-/tmp}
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
echo "  $(wc -c < "$SO") octets"

echo "== dépendances dynamiques (NEEDED) =="
"$READELF" -d "$SO" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p' > "$TMP/oell_needed.txt"
sed 's/^/  /' "$TMP/oell_needed.txt"
if grep -qE '^lib(c\+\+_shared|omp|gomp|stdc\+\+)\.so' "$TMP/oell_needed.txt"; then
  echo "ERREUR : dépendance à une bibliothèque C++/OpenMP qui ne serait pas dans l'APK"
  fail=1
fi
unknown=$(grep -vxE 'libc\.so|libm\.so|libdl\.so|liblog\.so|libandroid\.so' "$TMP/oell_needed.txt" || true)
if [ -n "$unknown" ]; then
  echo "AVERTISSEMENT : dépendances hors de la liste habituelle (libc, libm, libdl, liblog, libandroid) :"
  echo "$unknown" | sed 's/^/  /'
fi

echo "== symboles exportés =="
"$NM" -D --defined-only "$SO" | awk '$2=="T" {print $3}' > "$TMP/oell_syms.txt"
jni=$(grep -c '^Java_com_oell_engine_GGUFEngine_' "$TMP/oell_syms.txt" || true)
# Prétraitement des photos pour l'OCR (src/ocrprep.rs) : une seule fonction JNI, dans sa propre classe Kotlin (OcrPrep).
ocr=$(grep -c '^Java_com_oell_engine_OcrPrep_nativePrepare$' "$TMP/oell_syms.txt" || true)
# Schémas de circuits (src/circuit.rs) : de même, une seule fonction, dans CircuitDraw.
circuit=$(grep -c '^Java_com_oell_engine_CircuitDraw_nativeRender$' "$TMP/oell_syms.txt" || true)
KNOWN='^(Java_com_oell_engine_GGUFEngine_|Java_com_oell_engine_OcrPrep_nativePrepare$|Java_com_oell_engine_CircuitDraw_nativeRender$)'
other=$(grep -vcE "$KNOWN" "$TMP/oell_syms.txt" || true)
echo "  fonctions JNI : $jni (attendu 10) ; prétraitement OCR : $ocr (attendu 1) ; autres symboles exportés : $other (attendu 0)"
[ "$jni" -eq 10 ] || { echo "ERREUR : le nombre de fonctions JNI exportées n'est pas 10"; fail=1; }
[ "$circuit" -eq 1 ] || { echo "ERREUR : CircuitDraw_nativeRender n'est pas exportée exactement une fois"; fail=1; }
[ "$ocr" -eq 1 ] || { echo "ERREUR : OcrPrep_nativePrepare n'est pas exportée exactement une fois"; fail=1; }
if [ "$other" -ne 0 ]; then
  echo "ERREUR : symboles exportés inattendus :"
  grep -vE "$KNOWN" "$TMP/oell_syms.txt" | head -10 | sed 's/^/  /'
  fail=1
fi

echo "== symboles non résolus (le runtime C++ doit être lié statiquement) =="
"$NM" -D --undefined-only "$SO" | awk '{print $NF}' | sed 's/@.*//' | sort -u > "$TMP/oell_undef.txt"
# Fournis par bionic (libc.so) : les seuls symboles __cxa_* qui peuvent rester non résolus.
cpp=$(grep -E '^(_Z|__gxx_|__cxa_)' "$TMP/oell_undef.txt" | grep -vE '^(__cxa_atexit|__cxa_finalize|__cxa_thread_atexit_impl)$' || true)
others=$(grep -vE '^(_Z|__gxx_|__cxa_)' "$TMP/oell_undef.txt" | wc -l | tr -d ' ')
echo "  non résolus hors C++ (fournis par libc, libm, libdl, liblog, libandroid) : $others"
if [ -n "$cpp" ]; then
  echo "ERREUR : symboles C++ non résolus : l'application ne chargerait pas la bibliothèque (dlopen)."
  echo "         Lier c++_static ET c++abi (variable OELL_CXX_STDLIB=c++_static, build.rs à jour)."
  echo "$cpp" | head -10 | sed 's/^/  /'
  fail=1
fi

echo "== alignement des segments (16 Kio requis pour Android 15+) =="
"$READELF" -lW "$SO" | awk '$1=="LOAD" {print $NF}' | sort -u > "$TMP/oell_align.txt"
sed 's/^/  /' "$TMP/oell_align.txt"
if [ ! -s "$TMP/oell_align.txt" ]; then
  echo "ERREUR : aucun segment LOAD lu (fichier invalide ?)"
  fail=1
else
  for a in $(cat "$TMP/oell_align.txt"); do
    if [ $((a)) -lt 16384 ]; then
      echo "ERREUR : un segment est aligné sur $a octets (< 16384 ; ajouter -Wl,-z,max-page-size=16384)"
      fail=1
    fi
  done
fi

if [ "$fail" -ne 0 ]; then
  echo "== ÉCHEC =="
  exit 1
fi
echo "== bibliothèque conforme =="

# Backend llama.cpp — notes d'intégration

État : **étape 2a** (chargement depuis un fd, informations, tokenisation, journal).
Prochaines étapes : 2b (contexte, génération, coût mémoire mesuré, parité du gabarit Gemma 4),
2c (branchement dans `ModelContext`), puis la vision (libmtmd) et le projet Android.

## Version épinglée

`third_party/LLAMA_CPP_COMMIT` fixe le commit de llama.cpp contre lequel la coquille C++ est écrite
et testée. `build.rs` **refuse** de compiler contre une autre version (sauf `OELL_LLAMA_ALLOW_MISMATCH=1`).

Changer de version = modifier ce fichier, puis `cargo test --features llama` et le diagnostic
`probe` : l'API C de llama.cpp bouge souvent (ex. `use_mmap` a été remplacé par `load_mode`), et la
coquille `csrc/oell_shim.cpp` est le seul endroit à adapter.

## Compiler

```sh
# Sous Termux, avec une copie de llama.cpp déjà au bon commit :
export LLAMA_CPP_DIR=$HOME/llama.cpp
cargo build --release --features llama

# Ailleurs (CI, machine neuve) : récupérer le commit épinglé dans third_party/
sh scripts/fetch-llama.sh
cargo build --release --features llama
```

Prérequis : `cmake`, un compilateur C/C++ (clang sous Termux). La première compilation de llama.cpp
prend plusieurs minutes ; elle est ensuite réutilisée tant que ni `csrc/` ni le commit ne changent.

| Variable | Rôle | Défaut |
|---|---|---|
| `LLAMA_CPP_DIR` | copie de llama.cpp à utiliser | `third_party/llama.cpp` |
| `OELL_LLAMA_ALLOW_MISMATCH=1` | accepter un autre commit | refusé |
| `OELL_GGML_NATIVE=0\|1` | `-march=native` | 1 en compilation native, 0 en croisé |
| `OELL_GGML_OPENMP=0\|1` | OpenMP | 0 (évite `libomp.so` dans l'APK) |
| `OELL_CXX_STDLIB=<nom>` | bibliothèque C++ liée | `c++_shared` (Android), `c++` (Apple), `stdc++` |
| `OELL_CMAKE_ARGS="-DK=V …"` | définitions CMake en plus | — |

## Diagnostic sur le vrai modèle

```sh
cargo run --release --features llama --example probe -- ~/models/gemma-4-E4B-it-Q3_K_M.gguf
# options : -v (journal complet de llama.cpp) · --dump-template gabarit.jinja
```

Il contrôle, sur le vrai vocabulaire : chargement depuis un fd, empreinte mémoire (RssAnon /
RssFile), tokenisation, rendu Gemma 4 de Rust, et la couverture de `template::neutralize`.

## Tests sans vrai modèle

```sh
pip install gguf numpy
python3 scripts/make_tiny_gguf.py tiny.gguf          # 0,5 Mo, poids aléatoires
OELL_TEST_GGUF=$PWD/tiny.gguf cargo test --features llama
```

## Parité du gabarit Gemma 4

`template::Gemma4Template` est vérifié contre le VRAI gabarit Jinja du GGUF (celui qu'utilise
`--jinja`) : `tests/fixtures/gemma4_golden.json` contient des rendus produits par ce gabarit, et
`tests/gemma4_golden.rs` exige les mêmes chaînes. Quand le modèle ou llama.cpp change :

```sh
cargo run --release --features llama --example probe -- MODELE.gguf --dump-template gabarit.jinja
python3 scripts/gen_gemma4_golden.py gabarit.jinja      # pip install jinja2
cargo test --test gemma4_golden
```

Écarts volontaires avec le gabarit réel : sans message système, oell injecte `DEFAULT_SYSTEM`
(le gabarit réel n'émet alors aucun tour système) ; les outils et les images ne sont pas rendus
par ce gabarit (les images passent par les marqueurs de libmtmd, voir l'étape vision).

## Choix de conception

- **Coquille C++ mince** (`csrc/oell_shim.*`) entre Rust et llama.cpp : Rust ne voit qu'une dizaine
  de fonctions C à types simples ; aucune exception C++ ne franchit la frontière.
- **Chargement par descripteur de fichier** : `llama_model_load_from_file_ptr(fdopen(fd))`. Le fd
  reste ouvert tant que le modèle vit, puis est fermé avec lui ; il est fermé aussi sur tout échec.
  Pas de contournement par `/proc/self/fd`.
- **mmap explicite** (`load_mode = MMAP`), CPU seulement (`n_gpu_layers = 0`).
- **Bibliothèques statiques** compilées en code indépendant de la position (elles finissent dans un
  `.so`) ; pour l'APK : `OELL_CXX_STDLIB=c++_static`.

## Points d'attention connus

- **WebP** : `vision.rs` accepte le WebP, mais libmtmd ne le décode pas (stb_image l'ignore ; son
  repli appelle un `ffmpeg` externe, absent d'Android). À traiter avec la vision : convertir en
  JPEG/PNG côté Kotlin, ou retirer le WebP.
- **`neutralize`** repose sur une liste fixe de jetons ; le diagnostic `probe` mesure combien de
  jetons spéciaux du vrai vocabulaire lui échappent. Cible : une neutralisation pilotée par le
  vocabulaire du GGUF.
- **Repack des poids** (`use_extra_bufts`, activé par défaut) : accélère le CPU mais peut copier
  les poids en mémoire anonyme au lieu de les laisser mappés (donc réclamables). Le diagnostic
  affiche RssAnon / RssFile après chargement ; à mesurer avant de décider.

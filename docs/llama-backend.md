# Backend llama.cpp — notes d'intégration

État : **étape 3b** — texte et images. Le backend gère le contexte, le flux, l'annulation, la réutilisation
du préfixe de la KV, les mesures et, avec un projecteur multimodal (mmproj), les images (libmtmd), le
projecteur étant chargé à la demande puis libéré. Il est branché dans `default_backend()`, donc dans la
couche JNI quand la feature `llama` est active. Prochaine étape : projet Android et CI (voir le README et
`docs/android-wip/`).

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

## Conversation de test avec mesures

```sh
cargo build -j4 --release --features llama --example chat
./target/release/examples/chat ~/models/gemma-4-E4B-it-Q3_K_M.gguf
# options : --ctx N · --threads N · --max-new N · --lazy on|auto|off · --repack on|off
#           --system TEXTE · --prompt TEXTE (répétable) · --raw (montre les jetons de contrôle) · -v
```

Sans `--prompt`, c'est un REPL (`/quit`, `/reset`, `/mem`). Il passe par `ModelContext` : gabarit,
neutralisation, ajustement du contexte, politique adaptative, contrôleur et retour arrière sont
exercés. Après chaque tour : durée, mémoire (RssAnon / RssFile) et défauts de page majeurs ; le
journal `[oell] génération` donne les vitesses du prompt et de la génération, et le nombre de jetons
du prompt réutilisés depuis le tour précédent.

## Comparer les réglages de chargement

```sh
sh scripts/ab_lazy.sh ~/models/gemma-4-E4B-it-Q3_K_M.gguf > ~/ab.txt 2>&1
```

Trois réglages, mêmes questions, mêmes mesures : `--lazy auto` (défaut de llama.cpp),
`--lazy on`, `--lazy on --repack off`.

Le premier diagnostic réel (Gemma 4 E4B Q3_K_M, Termux) a montré qu'avec `lazy auto` **tout** le
fichier est préchargé au chargement (RssFile +3717 Mo pour un fichier de 3,78 Go) et que 842 Mo de
mémoire anonyme s'y ajoutent. Cause : mmap préfaute le fichier entier (`MAP_POPULATE`) sauf pour les
tenseurs « paresseux », et le mode auto ne l'applique qu'au-delà de 4 Gio ; or Gemma 4 range ses
embeddings par couche (énormes, lus ligne par ligne) dans un tenseur plus petit que cela.

### Résultats mesurés (Gemma 4 E4B Q3_K_M, téléphone à 4 cœurs performants, contexte 4096)

Deux tours de 40 jetons par réglage, `scripts/ab_lazy.sh`, mêmes questions.

| Réglage | Chargement | RssAnon | RssFile | MemAvailable | Prompt | Décodage | Défauts majeurs |
|---|---|---|---|---|---|---|---|
| `lazy auto` + repack | 7,5 s | 1067 Mo | 3762 Mo | 3824 Mo | 10,1 jetons/s | 4,8–5,2 jetons/s | +814 |
| `lazy on` + repack | 1,7 s | 1074 Mo | 2337 Mo | 3689 Mo | 10,2 jetons/s | 4,3–5,0 jetons/s | 0 |
| `lazy on`, sans repack | 0,9 s | 304 Mo | 2324 Mo | 4316 Mo | 9,1 jetons/s | 5,3 jetons/s | 0 |

Décision : **`lazy on` et sans repack** par défaut (`LoadOptions::default()`). La table d'embeddings
par couche (≈ 1,4 Go) n'est plus préchargée ; la copie de repack (≈ 770 Mo anonymes) disparaît ; plus
aucun défaut de page majeur ; seul le prompt va ~10 % moins vite. Les réglages restent modifiables
(`--lazy`, `--repack` dans `chat`, `LlamaOptions` dans le code) : à réexaminer sur un appareil avec i8mm.

Autres constats de ces mesures : le contexte 4096 coûte ≈ 225 Mo (≈ 55 Kio par jeton, fixe compris) ;
le prompt avance à ≈ 10 jetons/s quel que soit le réglage, donc un prompt froid de 70 jetons coûte
≈ 7 s et le cache de préfixe est ce qui rend la conversation fluide (second tour : 22 jetons décodés
sur 133).

## Vision (images)

Gemma 4 E4B se décrit avec un second fichier, le **projecteur** (`mmproj`), qui transforme une image en
jetons que le modèle lit. À mettre à côté du modèle (≈ 1 Go en F16) :

```sh
mkdir -p ~/models
curl -C - -L -o ~/models/mmproj-F16.gguf \
  https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/mmproj-F16.gguf
```

Essai, puis mesure du coût d'une image selon le plafond de jetons (70, 140 ou 280) :

```sh
./target/release/examples/chat ~/models/gemma-4-E4B-it-Q3_K_M.gguf \
  --mmproj ~/models/mmproj-F16.gguf --image photo.jpg --prompt "Décris cette image."
sh scripts/ab_vision.sh ~/models/gemma-4-E4B-it-Q3_K_M.gguf ~/models/mmproj-F16.gguf photo.jpg > ~/vision_ab.txt 2>&1
```

Ce qu'il faut savoir :

- **Formats** : JPEG, PNG, BMP, GIF. Le WebP n'est pas décodé (libmtmd passerait par `ffmpeg`, absent
  d'Android) : le backend le refuse avec un message clair ; côté Android, convertir en JPEG ou PNG.
- **Un marqueur `<__media__>` par image** dans le prompt, dans l'ordre. `ModelContext` les pose après
  neutralisation du texte de l'utilisateur ; le backend compare leur nombre à celui des images avant
  d'appeler libmtmd.
- **Une image coûte des jetons de prompt** : `--image-tokens` plafonne leur nombre (Gemma 4 : 70, 140,
  280 ; jamais plus de 512, la taille du micro-lot). À ≈ 10 jetons/s, 280 jetons coûtent ≈ 28 s, sans
  compter l'encodage de l'image.
- **KV** : un tour avec image repart toujours d'une KV vide (aucun préfixe réutilisé), et le tour
  suivant aussi (la KV ne se décrit plus par une suite de jetons). Seules les images du dernier message
  sont envoyées au modèle.
- **Mémoire et résidence** : le projecteur est lu en entier en mémoire anonyme (≈ sa taille, 953 Mo mesurés)
  tant qu'il est chargé, et il se recharge en ≈ 2 s. `VisionResidency::OnDemand` (défaut) le charge pour
  chaque tour avec image et le libère juste après (succès ou échec) ; `Resident` le garde. Le backend
  garde le descripteur (ou le chemin) du mmproj pour pouvoir le recharger ; `unload_projector()` le libère
  à la main (à brancher sur `onTrimMemory` côté Android). `chat --vision demand|resident` et
  `scripts/ab_residency.sh` comparent les deux modes sur le vrai modèle. `ModelContext::attach_vision`
  réserve la taille du fichier + 256 Mo pour planifier le contexte, projecteur chargé ou non (prudent).
- **Chemin, pas descripteur** : libmtmd charge le projecteur par son chemin. Le backend rouvre le
  descripteur par `/proc/self/fd/N`, ce qui marche pour un fichier ordinaire. Sous Android, un document
  choisi par SAF ne se rouvre pas forcément par son chemin : le copier d'abord dans le stockage privé de
  l'application (≈ 1 Go, une seule fois) puis transmettre le descripteur de la copie.
- Le même projecteur contient aussi l'encodeur audio de Gemma 4 : de la voix en entrée serait possible
  plus tard.

## Tests sans vrai modèle

```sh
pip install gguf numpy
python3 scripts/make_tiny_gguf.py tiny.gguf                       # modèle texte, 0,5 Mo, poids aléatoires
python3 scripts/make_tiny_mmproj.py tiny-mmproj.gguf tiny.png     # projecteur CLIP+MLP et image de test
OELL_TEST_GGUF=$PWD/tiny.gguf OELL_TEST_MMPROJ=$PWD/tiny-mmproj.gguf OELL_TEST_IMAGE=$PWD/tiny.png \
  cargo test --features llama
```

Les tests qui ont besoin d'un fichier s'ignorent sans la variable correspondante. Les réponses sont du
bruit : on vérifie la mécanique (flux, annulation, cache de préfixe, KV après une image, marqueurs,
erreurs), pas la qualité.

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
- **Cache de préfixe** : la KV garde les jetons du tour précédent ; au tour suivant, seul le suffixe
  nouveau du prompt est décodé. Si le retour en arrière partiel est refusé (cache SWA), on repart de
  zéro, sans erreur. Après toute annulation en plein calcul, la KV est vidée.
- **Annulation** : surveillée avant chaque morceau de prompt, avant chaque jeton ET pendant le calcul
  (callback d'abandon de ggml).
- **Flux UTF-8** : un jeton peut couper un caractère en deux ; la fin incomplète est gardée pour le
  morceau suivant (aucun « � » parasite).
- **Blocs de raisonnement** `<|channel>…<channel|>` masqués par défaut (`suppress_thinking`) ; `--raw`
  les montre.
- **Ordre de libération** : l'ancien contexte est libéré AVANT d'allouer le nouveau (pic mémoire =
  maximum, pas somme) ; les poids ne sont jamais rechargés.
- **Vision par libmtmd** : décodage des images (stb_image), découpage du prompt aux marqueurs, encodage,
  puis évaluation de tous les morceaux dans la KV par le helper de libmtmd ; la génération reprend
  ensuite avec la même boucle que pour le texte. Pas de sous-processus (`LLAMA_SUBPROCESS=OFF`).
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
- **Budget mémoire** (`Device::spendable_mb`) : il ajoute à `MemAvailable` toute la mémoire anonyme
  du processus, y compris celle des poids (jusqu'à 770 Mo de copie de repack) qu'une reconstruction
  du contexte ne libère pas ; le budget annoncé (3953 / 3823 / 3701 Mo selon le réglage) décroît alors
  que la mémoire réellement disponible augmente. Et `MemAvailable` compte les pages du modèle mappé,
  que le noyau peut évincer au détriment de notre propre vitesse. À corriger avec une base mesurée
  après chargement.
- **Coût du contexte** : le modèle par défaut (512 Mo fixes + 128 Kio/jeton ≈ 1 Go à 4096) est ≈ 4 fois
  trop pessimiste pour Gemma 4 (≈ 225 Mo mesurés) ; à remplacer par une mesure réelle. Conséquence : à
  4096, la mémoire n'est pas le facteur limitant, la vitesse du prompt l'est.

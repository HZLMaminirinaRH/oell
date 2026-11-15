# Backend llama.cpp — notes d'intégration

État : **étape 3b validée sur téléphone** — texte et images. Le backend gère le contexte, le flux, l'annulation, la réutilisation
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

Sous Termux, sauf export dans `~/.bashrc`, `LLAMA_CPP_DIR` n'existe pas dans une nouvelle session : sans lui,
`build.rs` échoue (il cherche `third_party/llama.cpp`). Le passer à chaque commande
(`LLAMA_CPP_DIR=$HOME/llama.cpp cargo …`) et n'enchaîner un test ou un A/B qu'après `Finished`, sinon ils
tournent sur l'ancien binaire.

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
  tant qu'il est chargé, et il se recharge en ≈ 1,5 s (1,4–1,7 s mesurés). `VisionResidency::OnDemand` (défaut) le charge pour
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

### Résidence du projecteur : mesures (étape 3b)

`scripts/ab_residency.sh`, contexte 4096, une image puis une question sans image puis la même image ; les
trois valeurs d'une cellule sont celles des tours 1, 2 et 3.

| Passage | Mode | Budget annoncé | RssAnon : projecteur prêt → fin des tours | MemAvailable (fin des tours) | Défauts majeurs par tour | Prompt (jetons/s) | Chargement du projecteur |
|---|---|---|---|---|---|---|---|
| 1 (ancien budget) | `resident` | 2852 Mo | 1257 → 45 / 33 / 578 Mo | 3571 / 3390 / 3159 | +5 431 / +65 540 / +92 372 | 4,7 / 4,8 / 6,9 | 1,8 s, une fois |
| 1 | `demand` | 3247 Mo | 305 → 346 / 348 / 279 Mo | 4247 / 4109 / 4220 | +44 / +0 / +21 | 6,3 / 7,1 / 6,3 | 2,1 s (contrôle), puis 1,7 s et 1,4 s |
| 2 (budget corrigé) | `resident` | 1678 Mo | 1257 → 1290 / 1151 / 1158 Mo | 3260 / 3308 / 3204 | +74 / +1 392 / +40 891 | 6,1 / 6,4 / 5,5 | 1,9 s, une fois |
| 2 | `demand` | 2167 Mo | 305 → 346 / 348 / 348 Mo | 4330 / 4296 / 4253 | +14 / +0 / +0 | 5,4 / 6,2 / 5,3 | 2,1 s (contrôle), puis 1,5 s et 1,5 s |

- **Mémoire** : `demand` économise 952 Mo de mémoire anonyme au repos et laisse 0,7 à 1,1 Go de
  `MemAvailable` en plus ; le coût est un rechargement d'≈ 1,5 s par tour avec image.
- **Thrash** : `resident` en subit (1er passage : contexte réduit à 3072 par le contrôleur au tour 3 ; 2e
  passage : 763 défauts majeurs/s au tour 3, sans réaction car une seule observation) ; `demand` jamais.
- **Planificateur** : avec le budget corrigé et `gemma4_e4b()`, `permis 4096` à chaque tour dans les deux
  modes au 2e passage.
- **Vitesse** : aucun gagnant net, le classement s'inverse d'un passage à l'autre (état de la mémoire,
  température ; `resident` passe en premier, donc sur un cache de pages froid : chargement 2,8–3,9 s contre
  1,1–1,2 s).
- **Sortie identique** : non vérifiable (échantillonnage aléatoire). Le prompt compte 201 jetons au tour 1
  dans les quatre séries, et les écarts des tours suivants (118/122 et 276/278 au 1er passage, 120/127 et
  276/283 au 2e) valent exactement l'écart de longueur des réponses précédentes.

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
- **Budget mémoire** (`Device::spendable_after_release_mb`, corrigé le 15/11/2026) :
  `MemAvailable + libéré − max(marge, RssFile)`, où `libéré = min(RssAnon, coût du plus grand contexte +
  projecteur réservé)`. L'ancien calcul ajoutait toute la mémoire anonyme du processus (copies de repack
  comprises, qu'une reconstruction du contexte ne libère pas) et comptait les pages du modèle mappé comme
  dépensables : le budget annoncé (3953 / 3823 / 3701 Mo selon le réglage) décroissait alors que la mémoire
  réellement disponible augmentait. Limites : `libéré` est une borne (le backend devrait fournir la mémoire
  exacte du contexte) ; sous pression le noyau sort la mémoire anonyme de la RAM (RssAnon à 45 Mo observé) ;
  le thrash de `resident` n'est pas prédit par le budget, seul le contrôleur le voit.
- **Coût du contexte** : `CostModel::gemma4_e4b()` (96 Mo + 46 Kio/jeton ≈ 280 Mo à 4096, soit 225 Mo mesurés
  + 25 %) est branché dans `cost_model()`. `CostModel::default()` (512 Mo + 128 Kio/jeton ≈ 1 Go à 4096, ≈ 4
  fois trop pessimiste pour Gemma 4) ne sert plus qu'aux backends sans mesure et aux tests. Un seul point
  est mesuré : la répartition fixe/pente est une hypothèse prudente, à affiner par un ajustement sur deux
  mesures (1024 et 4096). À 4096, la mémoire n'est pas le facteur limitant, la vitesse du prompt l'est.

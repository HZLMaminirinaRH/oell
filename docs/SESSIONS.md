# Journal des sessions

## Session 1 (5 – 13 novembre 2026)

### Accompli
- Rangement des scripts fournis en projet (`oell_core` 0.2.0, Rust ≥ 1.75, façade Kotlin dans `android/`),
  dépôt GitHub privé `HZLMaminirinaRH/oell`, 58 tests. Correction : le contrôle de mémoire minimale se
  faisait *après* le chargement des poids (`model.rs`).
- **2a** : coquille C++ (`csrc/`) entre Rust et llama.cpp, commit de llama.cpp épinglé
  (`third_party/LLAMA_CPP_COMMIT`), `build.rs` qui refuse un autre commit, chargement par descripteur de
  fichier (`llama_model_load_from_file_ptr`), tokenisation, diagnostic `probe`.
- **Gabarit Gemma 4** : comparé au vrai Jinja du GGUF (test de parité `tests/gemma4_golden.rs`) ; deux
  écarts corrigés (`<|think|>` collé au texte système ; blocs de raisonnement retirés de l'historique).
- **2b** : génération en flux (UTF-8 propre), annulation même en plein calcul, cache de préfixe de la KV,
  blocs de raisonnement masqués, exemple `chat` avec mesures, comparaison des réglages de chargement.
- **2c** : backend branché dans `default_backend()` (donc le JNI).
- **3** : vision par libmtmd, mini-projecteur de test (`scripts/make_tiny_mmproj.py`), validée avec le vrai
  projecteur de Gemma 4.
- **3b** : projecteur chargé à la demande (`VisionResidency::OnDemand` par défaut) : codé, 101 tests avec
  la feature `llama`, **pas encore mesuré sur le téléphone**.

### Difficultés rencontrées et solutions
- **Mémoire au chargement** : tout le fichier devenait résident (RssFile +3717 Mo) plus 842 Mo anonymes.
  Cause : mmap préfaute tout sauf les tenseurs « paresseux », que le mode auto ne choisit qu'au-delà de
  4 Gio. Solution : `lazy on` + sans repack (mesuré : 0,9 s, 304 Mo, 5,3 jetons/s, aucun défaut majeur).
- **API de llama.cpp qui bouge** (`use_mmap` → `load_mode`, `llama_sampler_init_penalties(n_vocab, …)`,
  libmtmd très différente de ce qu'on connaît) : tout est absorbé dans la coquille, écrite contre le commit
  épinglé et vérifiée par compilation ; la mise à jour de llama.cpp = modifier `LLAMA_CPP_COMMIT` + tests.
- **Liaison** : bibliothèque `vendor-hash` oubliée pour libmtmd ; archives statiques compilées en code
  indépendant de la position ; ordre de liaison ; `c++_shared` sous Termux, `c++_static` pour l'APK.
- **libmtmd charge par chemin** (pas de descripteur) : le backend rouvre `/proc/self/fd/N`. Sous Android,
  un document SAF peut ne pas se rouvrir par son chemin : copier le mmproj dans le stockage privé.
- **WebP** non décodé (libmtmd passerait par ffmpeg) : refusé avec un message clair ; convertir côté Kotlin.
- **Marqueurs d'image** : libmtmd répond par des codes variables quand leur nombre ne correspond pas aux
  images : le nombre est vérifié dans la coquille, avec un message explicite.
- **Termux** : plantages malgré `termux-wake-lock` pendant de longues opérations → sorties redirigées vers
  des fichiers ; `-j4` pour limiter la mémoire de compilation. Chemins avec espaces non entourés de
  guillemets → scripts de mesure qui vérifient leurs arguments.
- **Outils à jour (Termux au 11/11/2026 : nodejs 26.13.0, openjdk-25 25.0.5, git 2.56.1, Rust 1.99.1,
  clang 21.1.8)** : le code est testé en Rust 1.75 (MSRV) et 1.91 ; un clippy récent a signalé un lint
  (`cloned_ref_to_slice_refs`, corrigé dans `tests/gemma4_golden.rs`). **Pour la CI** : ne pas figer d'anciennes
  versions d'actions (celles de Node 20 sont dépréciées) ; viser les dernières majeures (Node 24+) après
  vérification ; vérifier la compatibilité du JDK avec le plugin Android Gradle avant de prendre JDK 25 ;
  **le jeton GitHub doit avoir la portée `workflow`** pour pousser un fichier de `.github/workflows/`
  (`gh auth refresh -s workflow`).
- **Non vérifié** : clippy récent sur le code llama.cpp (le contrôle 1.91 avec la partie C++ n'a pas
  abouti ici : machine à un seul cœur) ; tout ce qui touche à Android.
- **Reprise entre sessions** : le crédit limite la longueur des sessions ; l'état est donc porté par ce
  journal, le README et `docs/llama-backend.md`.

### Mesures réelles
Voir le tableau du README et `docs/llama-backend.md` (réglages de chargement, image, projecteur).

### Ouvert pour la prochaine session
1. Lancer `sh scripts/ab_residency.sh MODELE MMPROJ "IMAGE"` et valider 3b (mémoire au repos, coût du
   rechargement, sortie identique) — **fait en session 2**.
2. Corriger le budget mémoire et le modèle de coût (voir README) — **fait en session 2**.
3. Étape 4 : voir `docs/android-wip/README.md` et la feuille de route du README.

## Session 2 (15 novembre 2026)

### Accompli
- **3b validée sur téléphone** (`scripts/ab_residency.sh`, deux passages ; chiffres dans le README) : RssAnon
  au repos 305 Mo en `demand` contre 1257 Mo en `resident` ; rechargement du projecteur 1,4–1,7 s par tour
  avec image ; `demand` sans thrash (+0 à +44 défauts majeurs par tour), `resident` jusqu'à +92 372.
- **Budget mémoire corrigé** (`src/device.rs`, `src/policy.rs`) : il n'ajoute plus toute la mémoire anonyme
  du processus mais seulement ce que la reconstruction du contexte libère, et ne dépense plus les pages de
  poids résidentes (`plancher = max(marge, RssFile)`). Avant, le budget annoncé décroissait quand la mémoire
  réellement disponible augmentait (3953 / 3823 / 3701 Mo pour trois réglages de plus en plus sobres) ;
  maintenant il les classe dans le bon ordre. Budgets affichés à mémoire disponible voisine : 2852 / 3247 Mo
  avant (`resident` / `demand`), 1678 / 2167 Mo après.
- **Modèle de coût du contexte** : `CostModel::gemma4_e4b()` (≈ 280 Mo à 4096 : 225 Mo mesurés + 25 %),
  branché dans `cost_model()` de `src/llama.rs` ; `CostModel::default()` est inchangé (les autres tests
  s'appuient dessus).
- 7 tests de plus (2 dans `device.rs`, 5 dans `policy.rs`), dont des relevés réels (classement des trois
  réglages de chargement, contexte conservé avec et sans projecteur) ; 4 d'entre eux échouent avec l'ancien
  comportement. Vérifiés dans un banc d'essai isolé (Rust 1.75, fmt, clippy `-D warnings`) puis sur le
  téléphone.

### Difficultés rencontrées et solutions
- **Premier A/B 3b sans aucune mesure** : « option inconnue : --vision » dans les deux modes. Cause :
  l'exemple `chat` n'avait pas été recompilé avec `--features llama` après la mise à jour du code
  (`cargo test --locked` ne reconstruit pas les exemples). Le script affichait « terminé » malgré les deux
  échecs : à corriger (code retour ≠ 0, refuser un binaire plus ancien que `examples/chat.rs`).
- **Sans le branchement du coût, le budget corrigé aurait dégradé `demand`** : avec le défaut d'≈ 1 Go et le
  projecteur réservé (1200 Mo), 4096 exigeait 2224 Mo pour un budget de 2133 à 2352 Mo selon le relevé
  (2e passage : marge de 52 à 128 Mo ; 1er passage : négative sur 3 relevés sur 4). Avec `gemma4_e4b()`, la
  marge est d'≈ 800 Mo ; `permis 4096` à chaque tour en `demand`.
- **Compilation sans `LLAMA_CPP_DIR`** : `build.rs` échoue (il cherche `third_party/llama.cpp`) alors que la
  copie est dans `~/llama.cpp`. À passer à chaque commande cargo ; et n'enchaîner l'A/B qu'après `Finished`,
  sinon il tourne sur l'ancien binaire.
- **Comparaison de vitesse non concluante** : le 1er passage donnait `demand` plus rapide (thrash de
  `resident`), le 2e `resident` légèrement plus rapide ; l'ordre (le cache de pages est froid pour le
  premier mode) et la température faussent la comparaison. Ne retenir que la mémoire, le rechargement et
  l'absence de thrash.
- **Le thrash de `resident` n'est pas prédit par le budget** (2e passage : 763 défauts majeurs/s au tour 3
  avec `permis 4096`) : c'est le rôle du contrôleur, qui exige deux observations de suite.

### Mesures réelles
Voir le tableau « Résidence du projecteur » du README et `docs/llama-backend.md`.

### Pistes pour l'étape 4 (à valider)
- **CI = machine de build** (APK en artefact, installable depuis le téléphone). D'après les notes de l'AGP
  9.0.1 (janvier 2026, à revérifier si une version plus récente est sortie) : JDK 17 minimum, Gradle 9.1.0
  minimum, NDK r28c par défaut, à fixer explicitement (même version pour `cargo-ndk`). Le JDK de Termux
  n'impose rien à la CI (`setup-java` 17 ou 21).
- **Contrôle CPU avant tout appel à ggml** : avec `-march=armv8.2-a+dotprod+fp16`, un CPU sans dotprod fait
  un SIGILL que `catch_unwind` n'attrape pas (voir `docs/android-wip/controle-cpu.rs.txt`).
- **SAF** : le modèle passe par descripteur (aucune copie de 3,78 Go) si le fd supporte mmap, sinon refus
  clair ; le mmproj est copié dans `noBackupFilesDir` (écrit en `.part`, taille vérifiée contre la source,
  puis renommé).
- **`unload_projector()` depuis `onTrimMemory`** : à sérialiser avec une génération en cours (sinon
  use-after-free) ; à vérifier dans `lib.rs`.

### Ouvert pour la prochaine session
1. Durcir `scripts/ab_residency.sh` (code retour, binaire à jour) et alterner l'ordre des modes.
2. Étape 4 : voir les pistes ci-dessus, `docs/android-wip/README.md` et la feuille de route du README.

## Session du 28 décembre 2026

- Préparation du moteur au chargement : 1er mot après 3 s à la première question (constaté sur téléphone).
- Formules lisibles ; réponse brève aux remerciements ; boutons regroupés sous « ⋯ Plus ».
- README, licence `Apache-2.0` (choisie à la place de la GPL), logo et contact.
- Constaté : fermeture par Android au repos en arrière-plan (mémoire) ; résumé des anciens échanges non enregistré.
- Entre les sessions 2 et celle-ci : voir `git log` (non détaillé dans ce journal).
- Résumé des anciens échanges désormais enregistré ; textes agrandis (15 sp au moins), zoom au pincement sur les autres écrans (non encore constaté sur téléphone).
- Préparation du moteur après une photo (le cache est effacé par le tour avec image) : effet à mesurer sur téléphone.
- 0.1.3 : « Quitter », option « Formules en LaTeX », photo signalée absente aux tours suivants, mention Gemma 4 retirée de Modèles.

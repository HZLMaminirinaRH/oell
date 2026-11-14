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
   rechargement, sortie identique).
2. Corriger le budget mémoire et le modèle de coût (voir README).
3. Étape 4 : voir `docs/android-wip/README.md` et la feuille de route du README.

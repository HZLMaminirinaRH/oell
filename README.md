<p align="center"><img src="docs/logo.png" alt="Logo OELL" width="180"></p>

# oell — moteur d'inférence GGUF multimodal adaptatif (Android)

**Contact :** [hzlmaminirinarh@duck.com](mailto:hzlmaminirinarh@duck.com)

`oell` exécute **hors-ligne** un modèle `.gguf` quantifié (cible : `gemma-4-E4B-it-Q3_K_M.gguf`), avec la
vision via un projecteur `mmproj`, sur Android 11+ (API 30+). Il **n'entraîne pas** et ne modifie
**jamais** les poids : ce qui évolue, c'est la configuration d'inférence (contexte, threads,
échantillonnage, résidence du projecteur) en fonction des ressources mesurées de l'appareil.

> **État au 28/12/2026** : l'application Android est construite par la CI GitHub et utilisée sur téléphone avec
> Gemma 4 E4B.

## Où en est-on

| Étape | Contenu | État |
|---|---|---|
| 1 | Rangement du projet, dépôt GitHub, tests, contrôle mémoire avant chargement | ✅ |
| 2a | Coquille C++ + llama.cpp épinglé, chargement par fd, tokenisation, diagnostic `probe` | ✅ validé (Gemma 4) |
| — | Parité du gabarit Gemma 4 avec le vrai Jinja (test sur des rendus de référence) | ✅ |
| 2b | Génération en flux, annulation, cache de préfixe, mesures, réglages de chargement | ✅ validé |
| 2c | Backend branché dans `default_backend()`, donc dans le JNI | ✅ exécuté sous Android |
| 3 | Vision (libmtmd) avec le projecteur de Gemma 4 | ✅ validé (vrai projecteur) |
| 3b | Projecteur chargé à la demande puis libéré | ✅ validé sur téléphone (`scripts/ab_residency.sh`, 2 passages) : −952 Mo de mémoire anonyme au repos, rechargement ≈ 1,5 s par image |
| — | Budget mémoire (poids mappés exclus, libération bornée) et modèle de coût du contexte mesuré | ✅ validé sur téléphone |
| 4 | Android : CI GitHub, compilation croisée (NDK), projet Gradle/Kotlin, application | ✅ APK installé sur téléphone |

## Application Android

**Constaté sur téléphone (28/12/2026)** : conversation, reprise du moteur après fermeture, préparation au
chargement (1er mot après 3 s à la première question), installation des formules lisibles et du menu
« ⋯ Plus ».

**Également livré** (état de validation non consigné ici) : photo et scan de feuille, mémoire des conversations,
dictée et mode Live, lecture vocale, bulle, paliers thermiques, schémas de circuits, export.

**Limites connues**

- Le modèle peut se tromper, en mathématiques aussi : vérifier avant de diffuser.
- Le résumé des anciens échanges n'est pas enregistré : il est perdu après une fermeture.
- Au repos en arrière-plan, Android peut fermer l'application pour libérer de la mémoire.
- La lecture vocale ne chante pas.

Détail des décisions, difficultés et pièges : [`docs/SESSIONS.md`](docs/SESSIONS.md). Intégration de
llama.cpp (version épinglée, options, tests, mesures) : [`docs/llama-backend.md`](docs/llama-backend.md).

## Reprendre le travail (nouvelle session)

1. Lire ce fichier, `docs/SESSIONS.md` et `docs/llama-backend.md`.
2. Sous Termux (`pkg install rust clang cmake git`), avec la copie de llama.cpp au commit épinglé
   (`third_party/LLAMA_CPP_COMMIT`) :

```sh
export LLAMA_CPP_DIR=$HOME/llama.cpp
cargo test --locked                                          # 65 tests + 2 de parité, sans C++
cargo build -j4 --release --features llama --example chat    # backend réel (quelques minutes la 1re fois)
./target/release/examples/chat ~/models/gemma-4-E4B-it-Q3_K_M.gguf --prompt "Bonjour"
```

3. Sans vrai modèle (mini-modèle, mini-projecteur et image de test aléatoires) : voir « Tests sans vrai
   modèle » dans `docs/llama-backend.md` (108 tests avec la feature `llama`).
4. **Fin de chaque session** : mettre à jour ce README (tableau d'état, mesures) et `docs/SESSIONS.md`
   (journal), puis `git add -A && git commit && git push`.

Sorties longues sous Termux : toujours les rediriger vers un fichier (`> ~/x.txt 2>&1`) ; Termux peut être
tué en cours de route.

## Mesures réelles (téléphone, Gemma 4 E4B Q3_K_M, 4 cœurs performants, NEON + DOTPROD, sans i8mm)

| Réglage de chargement | Chargement | RssAnon | Décodage | Défauts de page majeurs |
|---|---|---|---|---|
| `lazy auto` + repack (défaut de llama.cpp) | 7,5 s | 1067 Mo | 4,8–5,2 jetons/s | +814 |
| **`lazy on`, sans repack (défaut d'oell)** | **0,9 s** | **304 Mo** | **5,3 jetons/s** | **0** |

Le prompt avance à ≈ 10 jetons/s. Une image (projecteur F16, 990 Mo, +953 Mo de mémoire anonyme, chargé
en 1,8 s) : image + prompt en 22,7 s (plafond 70 jetons), 30,3 s (140), 54,6 s (280) ; la lecture d'un
document s'améliore avec le plafond (défaut : 280).

### Résidence du projecteur (3b) — `scripts/ab_residency.sh`, contexte 4096, image + 2 tours, deux passages

| | `resident` | `demand` (défaut) |
|---|---|---|
| RssAnon, projecteur prêt | 1257 Mo | **305 Mo** |
| MemAvailable après les tours | 3159–3571 Mo | **4109–4330 Mo** |
| Défauts de page majeurs par tour | +74 à +92 372 | **+0 à +44** |
| Projecteur | chargé une fois (1,8–1,9 s) | **rechargé à chaque tour avec image : 1,4–1,7 s** |

`resident` s'expose au thrash (jusqu'à ≈ 2 400 défauts majeurs/s ; au 1er passage RssAnon retombe à 45 Mo,
probablement envoyé en swap, et le contrôleur réduit le contexte à 3072) ; `demand` ne l'a jamais subi.
**Aucun gagnant net en vitesse** : le prompt avance à 4,7–6,9 jetons/s en `resident` et 5,3–7,1 en `demand`,
et le classement s'inverse d'un passage à l'autre (état de la mémoire, température). « Sortie identique »
n'est pas vérifiable (échantillonnage aléatoire dans `chat`) : on a vérifié à la place que le prompt compte
les mêmes jetons (201 pour la première image) et que les écarts suivants correspondent exactement à la
longueur des réponses précédentes. Détail par tour : `docs/llama-backend.md`.

## Architecture

```
Kotlin  GGUFEngine ──JNI──▶ lib.rs (registre de handles, exceptions typées, catch_unwind)
        StorageManager            │
                                  ▼
                           model.rs  ModelContext ── orchestre ──▶ backend.rs  trait Backend  (← llama.cpp / libmtmd, via la coquille csrc/)
                              │  ├─ policy.rs     Policy · Limits · plan()   (contraintes + budget mémoire)
                              │  ├─ adaptive.rs   Controller                 (hystérésis, retour arrière)
                              │  ├─ device.rs     /proc, cgroup, RLIMIT_AS   (mesures à l'exécution)
                              │  ├─ template.rs   gabarit Gemma 4 + neutralisation des jetons de contrôle
                              │  ├─ inference.rs  ajustement au contexte + détection de boucle en flux
                              │  └─ vision.rs     validation d'image + marqueurs média
```

## Comment l'adaptation fonctionne (ce que le code fait réellement)

**Budget mémoire**, calculé à l'exécution :

```
marge       = max(512 Mo ; MemTotal / 8)
plancher    = max(marge ; RssFile)    # MemAvailable compte nos pages de poids comme disponibles : ne pas les dépenser
libéré      = min(RssAnon ; coût(plus grand cran) + projecteur réservé)    # ce que la reconstruction du contexte libère
budget      = min(MemAvailable + libéré − plancher ; plafond cgroup + libéré − marge ; plafond RLIMIT_AS + libéré − marge)
coût(n_ctx) = tampons fixes + KV_par_token × n_ctx   (Gemma 4 E4B : 96 Mo + 46 Kio/jeton ≈ 280 Mo à 4096)
n_ctx       = plus grand cran de {4096, 3072, 2048, 1536, 1024}, ≤ plafond demandé, tel que coût(n_ctx) + projecteur réservé ≤ budget
threads     = min(plafond demandé ; cœurs performants ; 8)
```

Au chargement : contrôle du plancher mémoire (avant tout chargement) → contexte minimal → **warm-up** (un passage fait résider les poids réellement utilisés)
→ planification sur la mémoire *mesurée* → reconstruction du **contexte seul**. Les poids (`mmap`,
lecture seule) ne sont chargés qu'une fois. 

**Contrôleur** (règles bornées, reproductibles) :

| Signal mesuré | Réaction |
|---|---|
| contexte permis < contexte courant, ou > 50 défauts de page majeurs/s (thrash du mmap), 2 fois de suite | un cran de contexte en moins ; au minimum, un thread en moins |
| budget permettant plus, 3 fois de suite | un cran en plus, jamais au-dessus du plafond demandé |
| boucle de répétition détectée **pendant** la génération (arrêt + troncature) | `repeat_penalty` +0,05 (max 1,3), relâché après 5 générations propres. **La température n'est jamais abaissée.** |

Toute politique est **validée** (`Policy::validate`) avant d'atteindre le backend. Si le rebuild ou la
génération suivante échoue, **retour arrière** sur la dernière politique éprouvée ; si le retour
arrière échoue aussi, le moteur se déclare irrécupérable (`Poisoned`) et refuse proprement.
## Contraintes sur les réponses (« c-4096 + jinja »)

- Fenêtre bornée : `prompt + image(s) + génération ≤ n_ctx` ; génération ≤ `n_ctx / 2` ; l'historique est
  élagué par tours entiers (le message système et la dernière question sont toujours conservés).
- Gabarit **Gemma 4** (`<|turn>rôle\n…<turn|>`, vrai rôle `system`).
- Les jetons de contrôle saisis par l'utilisateur (`<turn|>`, `<bos>`, `<__media__>`…) sont neutralisés.
- Échantillonnage par défaut = fiche modèle : température 1,0 · top_p 0,95 · top_k 64.
- Le raisonnement de Gemma 4 est désactivé par défaut (`Gemma4Template { thinking: false }`).
## Écarts connus et feuille de route

- **Budget mémoire** : corrigé le 15/11/2026 (plancher `max(marge, RssFile)`, libération bornée : voir plus
  haut). Limites : `libéré` est une borne, car `RssAnon` peut contenir des copies de poids (le backend devrait
  fournir la mémoire exacte du contexte) ; sous pression le noyau sort la mémoire anonyme de la RAM (RssAnon à
  45 Mo observé), donc toute mesure de coût doit se faire juste après l'allocation ; le thrash de `resident`
  n'est pas prédit par le budget, seul le contrôleur le voit (défauts de page majeurs). Le projecteur réservé
  = taille du fichier + 256 Mo, chargé ou non.
- **Modèle de coût du contexte** : `CostModel::gemma4_e4b()` (96 Mo + 46 Kio/jeton ≈ 280 Mo à 4096, branché
  dans `cost_model()` du backend llama) remplace le défaut d'≈ 1 Go. Un seul point est mesuré (≈ 225 Mo à
  4096) : la répartition fixe/pente est une hypothèse prudente, à affiner par un ajustement sur deux mesures
  (1024 et 4096). Une autre taille de Gemma demande son propre coût. Le projecteur, lui, pèse ≈ 950 Mo.
- **Comparaison de sorties** : `chat` n'a pas d'option d'échantillonnage déterministe (`top_k 1`), donc les
  A/B ne peuvent pas comparer les textes ; ils comparent les nombres de jetons du prompt.
- **Prochains travaux** : enregistrer le résumé des anciens échanges ; lecture des sujets de mathématiques en photo.
- **Plus tard** : persistance de la KV du prompt système, projecteur « vision seule » ou Q8_0 (l'encodeur audio
  est chargé inutilement), threads du prompt et du décodage séparés, audio.

## Licence

Copyright © 2026 HZLMaminirinaRH.

oell est un logiciel libre : GNU GPL **version 2 ou ultérieure** (`GPL-2.0-or-later`), texte dans
[`LICENSE`](LICENSE), sans aucune garantie. Permission supplémentaire pour le scanner de documents :
[`NOTICE.md`](NOTICE.md). Les composants tiers et les modèles gardent leurs propres licences.

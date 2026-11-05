# oell — moteur d'inférence GGUF multimodal adaptatif (Android)

`oell` exécute **hors-ligne** un modèle `.gguf` quantifié (cible : `gemma-4-E4B-it-Q3_K_M.gguf`), avec la vision via un projecteur `mmproj`, sur Android 11+ (API 30+). Il **n'entraîne pas** et ne modifie **jamais** les poids : ce qui évolue, c'est la configuration d'inférence (contexte, threads,
échantillonnage) en fonction des ressources mesurées de l'appareil.

> **État (v0.2)** — Le cœur Rust (politique, contrôleur, garde-fous, JNI) est complet.
> **Le backend llama.cpp n'est pas encore lié** : `default_backend()` renvoie `NotLinkedBackend`, qui échoue (`UnsupportedOperationException`).

## Architecture

```
Kotlin  GGUFEngine ──JNI──▶ lib.rs (registre de handles, exceptions typées, catch_unwind)
        StorageManager            │
                                  ▼
                           model.rs  ModelContext ── orchestre ──▶ backend.rs  trait Backend  (← llama.cpp / libmtmd)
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
marge   = max(512 Mo ; MemTotal / 8)
budget  = min(MemAvailable ; plafond cgroup ; plafond RLIMIT_AS) + RssAnon  −  marge
coût(n_ctx) = tampons fixes + KV_par_token × n_ctx   (+ projecteur si chargé)
n_ctx       = plus grand cran de {4096, 3072, 2048, 1536, 1024}, ≤ plafond demandé, tel que coût ≤ budget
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
## Constat des réponses (« c-4096 + jinja »)

- Fenêtre bornée : `prompt + image(s) + génération ≤ n_ctx` ; génération ≤ `n_ctx / 2` ; l'historique est
  élagué par tours entiers (le message système et la dernière question sont toujours conservés).
- Gabarit **Gemma 4** (`<|turn>rôle\n…<turn|>`, vrai rôle `system`).
- Les jetons de contrôle saisis par l'utilisateur (`<turn|>`, `<bos>`, `<__media__>`…) sont neutralisés.
- Échantillonnage par défaut = fiche modèle : température 1,0 · top_p 0,95 · top_k 64.
- Le raisonnement de Gemma 4 est désactivé par défaut (`Gemma4Template { thinking: false }`).
## Backend llama.cpp (prochaine étape)

À implémenter derrière `trait Backend` (et à compiler avec le NDK : CMake, libc++ statique) :
chargement des poids depuis le fd (`mmap`, `use_mlock = false`), `rebuild_context` = libérer/recréer le
**seul** `llama_context`, `warmup` = décodage d'un token, `generate` en flux avec arrêt sur `<turn|>`,
tokenizeur réel (`count_tokens`), gabarit du GGUF (`render_chat`), coût mémoire mesuré (`cost_model`),
projecteur via libmtmd. Les noms d'API C bougent d'une version à l'autre : les vérifier contre l'en-tête
de la version épinglée. Penser à épingler le commit de llama.cpp.

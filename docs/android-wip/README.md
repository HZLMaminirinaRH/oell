# Travail préparatoire pour Android (étape 4) — NON appliqué

Ces fichiers ont été écrits avant la décision de traiter la vision d'abord. Ils ne sont ni compilés ni
exécutés par le projet : ils servent de point de départ pour l'étape 4, à relire et à tester.

| Fichier | Rôle | À revoir |
|---|---|---|
| `ci.yml` | CI GitHub : fmt, clippy, tests (avec mini-modèle), bibliothèque Android arm64-v8a | **mettre les actions à jour** (utilise `actions/checkout@v4`, `Swatinem/rust-cache@v2`, `nttld/setup-ndk@v1`, `taiki-e/install-action@v2`, `dtolnay/rust-toolchain`) : viser les dernières majeures (Node 24+) ; pousser un workflow exige le jeton GitHub avec la portée `workflow` ; à placer dans `.github/workflows/` |
| `check-android-lib.sh` | contrôles du `.so` : symboles JNI, bibliothèques requises, alignement 16 Ko | tester sur une vraie sortie du NDK |
| `build.rs.avec-android` | `build.rs` avec défauts de compilation croisée : `-march=armv8.2-a+dotprod+fp16` (`OELL_ARM_ARCH`), `c++_static` | à fusionner avec le `build.rs` actuel (qui lie aussi `mtmd` et `vendor-hash`) |
| `controle-cpu.rs.txt` | refus clair si le processeur n'a pas dotprod/fp16 avant de charger un modèle | à réintégrer dans `src/llama.rs` |

Rappels : minSdk 30 ; libmtmd charge par chemin (copier le mmproj dans le stockage privé) ; WebP à
convertir côté Kotlin ; compatibilité JDK / plugin Android Gradle à vérifier avant de retenir JDK 25.

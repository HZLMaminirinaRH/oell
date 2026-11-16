# Application Android OELL

Projet Gradle (AGP 9.3, Kotlin 2.4, Jetpack Compose) qui embarque la bibliothèque native `liboell_core.so`
(arm64-v8a uniquement, produite par `cargo-ndk`, jamais versionnée : `app/src/main/jniLibs/` est ignoré).

## Contenu
- `app/src/main/java/com/oell/engine/` : façade du moteur (`GGUFEngine`, `StorageManager`, `TextStats`).
- `app/src/main/java/com/oell/app/` : interface Compose (accueil, page du copyright, écrans en attente).
- `app/src/main/res/` : icône adaptative (vecteur), logo, icônes des cartes. L'icône se régénère avec `icon/make_icon.py`.

## Compiler
La CI (`.github/workflows/ci.yml`, job `android`) compile la bibliothèque puis l'APK debug, le dépose en artefact
et, sur `main`, dans la pré-version GitHub « dev » (lien direct, installable depuis le téléphone).
Pas de Gradle Wrapper : la CI installe Gradle 9.5.0. En local : `gradle -p android assembleDebug`.

## Signature
Les APK debug doivent partager la même clé pour se mettre à jour les uns par-dessus les autres. Créer la clé une fois
et la stocker dans le secret `OELL_DEBUG_KEYSTORE_B64` (voir le message de livraison de l'étape 4).

## Version
`versionName` : propriété `oell.versionName` (défaut 0.1.0) ; `versionCode` : numéro d'exécution de la CI.
L'accueil affiche la version réellement installée.

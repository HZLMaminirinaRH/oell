// Versions vérifiées dans les notes de version Android (AGP 9.3, juillet 2026) et sur le portail Gradle :
//   AGP 9.3.x  -> Gradle 9.5.0 minimum, JDK 17 minimum, NDK r28c par défaut, API 37 maximum.
//   Kotlin 2.4.0 (juin 2026) : le plugin du compilateur Compose porte la même version que Kotlin.
// Kotlin est intégré à l'AGP 9 : on n'applique PAS org.jetbrains.kotlin.android.
plugins {
    id("com.android.application") version "9.3.3" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.0" apply false
}

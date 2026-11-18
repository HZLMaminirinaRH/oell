// Versions vérifiées dans les notes de version Android (AGP 9.4, septembre 2026) :
//   AGP 9.4.0  -> Gradle 9.6.0 minimum (CI : 9.9.1), JDK 17 minimum (CI : 25), NDK r28c par défaut, API 37 maximum.
//   Kotlin 2.4.21 (celui embarqué par Gradle 9.9.1) : le plugin du compilateur Compose porte la même version.
// Kotlin est intégré à l'AGP 9 : on n'applique PAS org.jetbrains.kotlin.android.
plugins {
    id("com.android.application") version "9.4.0" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.21" apply false
}

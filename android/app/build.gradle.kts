plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.oell.app"
    compileSdk { version = release(37) }   // Compose 1.12 (BOM 2026.09.00) exige compileSdk 37 et l'AGP 9

    defaultConfig {
        applicationId = "com.oell.app"
        minSdk = 30            // Android 11
        targetSdk = 36
        // versionCode croît à chaque exécution de la CI : Android refuse d'installer une version plus basse.
        versionCode = (System.getenv("GITHUB_RUN_NUMBER") ?: "1").toInt()
        // Surchargeable : gradle -Poell.versionName=0.2.0
        versionName = providers.gradleProperty("oell.versionName").getOrElse("0.1.2")

        ndk { abiFilters += "arm64-v8a" }   // la bibliothèque Rust n'est produite que pour arm64
    }

    signingConfigs {
        // Clé de debug stable fournie par la CI (secret OELL_DEBUG_KEYSTORE_B64 écrit dans un fichier). Sans elle, AGP
        // génère une clé jetable par exécution, et Android refuse la mise à jour (« conflit avec un paquet existant »).
        create("oellDebug") {
            val keystore = System.getenv("OELL_DEBUG_KEYSTORE_FILE")
            if (keystore != null) {
                storeFile = file(keystore)
                storePassword = "android"
                keyAlias = "androiddebugkey"
                keyPassword = "android"
            }
        }
        // Clé des releases : fichier et mot de passe viennent des secrets de la CI, jamais du dépôt.
        create("oellRelease") {
            val keystore = System.getenv("OELL_RELEASE_KEYSTORE_FILE")
            if (keystore != null) {
                storeFile = file(keystore)
                storePassword = System.getenv("OELL_RELEASE_KEYSTORE_PASSWORD")
                keyAlias = "oell"
                keyPassword = System.getenv("OELL_RELEASE_KEYSTORE_PASSWORD")
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
            if (System.getenv("OELL_DEBUG_KEYSTORE_FILE") != null) signingConfig = signingConfigs.getByName("oellDebug")
        }
        release {
            isMinifyEnabled = false   // pas de R8 tant que le JNI n'a pas ses règles de conservation
            if (System.getenv("OELL_RELEASE_KEYSTORE_FILE") != null) signingConfig = signingConfigs.getByName("oellRelease")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures { compose = true }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.09.00"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    implementation("com.google.android.gms:play-services-mlkit-document-scanner:16.0.0")   // cadrage automatique
    implementation("cz.adaptech.tesseract4android:tesseract4android:4.9.0")   // OCR : Tesseract 5.5.1, Apache 2.0

    testImplementation("junit:junit:4.13.2")
}

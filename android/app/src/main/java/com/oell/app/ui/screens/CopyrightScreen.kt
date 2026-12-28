package com.oell.app.ui.screens

import android.os.Build
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.oell.app.ui.components.appVersionName
import com.oell.app.ui.components.glass
import com.oell.app.ui.theme.OellType
import java.time.LocalDate

/** Page décrite par « Copyright © » en bas de l'accueil. L'année suit la date du téléphone. */
@Composable
fun CopyrightScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val year = remember { LocalDate.now().year }
    val version = remember { appVersionName(context) }
    // Diagnostic utile aux premiers essais : la bibliothèque native est-elle bien dans l'APK et se charge-t-elle ?
    val nativeStatus = remember {
        runCatching { System.loadLibrary("oell_core") }.fold(
            onSuccess = { "prête" },
            onFailure = { "indisponible (${it.message})" },
        )
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .safeDrawingPadding()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 12.dp),
    ) {
        PageHeader("Copyright", "Informations légales", onBack)
        Spacer(Modifier.height(20.dp))

        Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(20.dp)) {
            Text("Copyright © $year OELL", style = OellType.cardTitle)
            Text("Logiciel libre : GNU GPL version 2 ou ultérieure, sans garantie.", style = OellType.body)
            Spacer(Modifier.height(10.dp))
            Text(
                "OELL est une application d'intelligence artificielle locale : le modèle s'exécute sur votre " +
                    "appareil, sans connexion.",
                style = OellType.body,
            )
        }
        Spacer(Modifier.height(14.dp))
        Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(20.dp)) {
            Text("Composants tiers", style = OellType.cardTitle)
            Spacer(Modifier.height(10.dp))
            Text("• llama.cpp : licence MIT.", style = OellType.body)
            Text("• Modèle Gemma : soumis à ses propres conditions d'utilisation.", style = OellType.body)
        }
        Spacer(Modifier.height(14.dp))
        Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(20.dp)) {
            Text("Informations techniques", style = OellType.cardTitle)
            Spacer(Modifier.height(10.dp))
            Text("Version : $version", style = OellType.body)
            Text("Architecture : ${Build.SUPPORTED_ABIS.firstOrNull() ?: "?"}", style = OellType.body)
            Text("Moteur natif : $nativeStatus", style = OellType.body)
        }
    }
}

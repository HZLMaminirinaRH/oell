package com.oell.app.ui.screens

import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import com.oell.app.ui.components.FillHeight
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.oell.app.EngineStatus
import com.oell.app.OellRuntime
import com.oell.app.PickedFile
import com.oell.app.ui.components.GlassButton
import com.oell.app.ui.components.glass
import com.oell.app.ui.theme.OellColors
import com.oell.app.ui.theme.OellType
import com.oell.engine.ModelNames
import java.util.Locale

private val Warning = Color(0xFFE5A07A)

private fun sizeLabel(bytes: Long): String = when {
    bytes <= 0L -> "taille inconnue"
    bytes >= (1L shl 30) -> String.format(Locale.FRANCE, "%.2f Go", bytes / (1L shl 30).toDouble())
    else -> String.format(Locale.FRANCE, "%.0f Mo", bytes / (1L shl 20).toDouble())
}

/** Choix du modèle et du projecteur par le sélecteur de fichiers d'Android, puis chargement du moteur. */
@Composable
fun ModelsScreen(onBack: () -> Unit) {
    val modelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) OellRuntime.pickModel(uri)
    }
    val mmprojPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) OellRuntime.pickMmproj(uri)
    }
    val folderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) OellRuntime.pickFolder(uri)
    }
    val copying = OellRuntime.copyProgress
    LaunchedEffect(Unit) { OellRuntime.scanFolder() }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .safeDrawingPadding()
            .padding(horizontal = 20.dp, vertical = 12.dp),
    ) {
        PageHeader("Modèles GGUF", "Choisissez vos cerveaux.", onBack)
        Spacer(Modifier.height(12.dp))
        BoxWithConstraints(modifier = Modifier.weight(1f)) {
        val viewport = maxHeight
        Column(
            modifier = Modifier.verticalScroll(rememberScrollState()).heightIn(min = viewport),
            verticalArrangement = FillHeight,
        ) {

        OellRuntime.lastExit?.let { report ->
            Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
                Text(text = "Dernière fermeture anormale", style = OellType.cardTitle)
                Spacer(Modifier.height(6.dp))
                SelectionContainer { Text(text = report, style = OellType.footer) }
            }
        }
        FolderCard(enabled = copying == null, onPickFolder = { folderPicker.launch(null) })
        FileCard(
            title = "Modèle principal",
            hint = "Fichier .gguf (≈ 3,8 Go pour Gemma 4 E4B Q3_K_M), lu en place : aucune copie.",
            file = OellRuntime.model,
            actionLabel = "Choisir un fichier .gguf",
            enabled = copying == null,
            progress = null,
            onPick = { modelPicker.launch(arrayOf("*/*")) },
        )
        FileCard(
            title = "Projecteur de vision (mmproj)",
            hint = "Optionnel. Copié dans le stockage privé de l'application (≈ 1 Go) : le moteur le charge par chemin.",
            file = OellRuntime.mmproj,
            actionLabel = "Choisir le mmproj .gguf",
            enabled = copying == null,
            progress = copying,
            onPick = { mmprojPicker.launch(arrayOf("*/*")) },
        )
        EngineCard()
        }
        }
    }
}

/** Les .gguf d'un dossier : un toucher choisit le modèle, ou le projecteur si son nom contient « mmproj ». */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun FolderCard(enabled: Boolean, onPickFolder: () -> Unit) {
    Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
        Text(text = "Dossier des modèles", style = OellType.cardTitle)
        Spacer(Modifier.height(4.dp))
        Text(
            text = "Par exemple Documents/Modeles. Android refuse la racine et le dossier Download.",
            style = OellType.cardSubtitle,
        )
        Spacer(Modifier.height(10.dp))
        for (file in OellRuntime.folderModels) {
            val projector = ModelNames.isProjector(file.name)
            val current = if (projector) OellRuntime.mmproj else OellRuntime.model
            val chosen = current?.name == file.name && current.sizeBytes == file.sizeBytes
            Text(
                text = (if (chosen) "✓ " else "") + file.name + " · " + sizeLabel(file.sizeBytes) +
                    if (projector) " · vision" else "",
                style = OellType.body,
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(enabled = enabled && !chosen) {
                        if (projector) OellRuntime.pickMmproj(file.uri) else OellRuntime.pickModel(file.uri)
                    }
                    .padding(vertical = 10.dp),
            )
        }
        when {
            OellRuntime.scanning -> Text(text = "Recherche…", style = OellType.cardSubtitle)
            OellRuntime.hasFolder && OellRuntime.folderModels.isEmpty() ->
                Text(text = "Aucun fichier .gguf dans ce dossier.", style = OellType.cardSubtitle)
        }
        Spacer(Modifier.height(10.dp))
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            GlassButton(text = "Choisir le dossier", onClick = onPickFolder, enabled = enabled)
            if (OellRuntime.hasFolder) {
                GlassButton(text = "Actualiser", onClick = OellRuntime::scanFolder, enabled = !OellRuntime.scanning)
            }
        }
    }
}

@Composable
private fun FileCard(
    title: String,
    hint: String,
    file: PickedFile?,
    actionLabel: String,
    enabled: Boolean,
    progress: Float?,
    onPick: () -> Unit,
) {
    Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
        Text(text = title, style = OellType.cardTitle)
        Spacer(Modifier.height(4.dp))
        Text(text = hint, style = OellType.cardSubtitle)
        Spacer(Modifier.height(10.dp))
        Text(text = file?.let { "${it.name} · ${sizeLabel(it.sizeBytes)}" } ?: "Aucun fichier choisi", style = OellType.body)
        if (progress != null) {
            Spacer(Modifier.height(8.dp))
            LinearProgressIndicator(
                progress = { progress },
                modifier = Modifier.fillMaxWidth(),
                color = OellColors.Gold,
                trackColor = OellColors.Gold.copy(alpha = 0.2f),
            )
            Text(text = "Copie… ${(progress * 100).toInt()} %", style = OellType.cardSubtitle)
        }
        Spacer(Modifier.height(12.dp))
        GlassButton(text = actionLabel, onClick = onPick, enabled = enabled)
    }
}

@Composable
private fun EngineCard() {
    val status = OellRuntime.status
    Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
        Text(text = "Moteur", style = OellType.cardTitle)
        Spacer(Modifier.height(8.dp))
        when (status) {
            EngineStatus.IDLE -> Text(text = "Non chargé.", style = OellType.body)
            EngineStatus.LOADING -> Row(verticalAlignment = Alignment.CenterVertically) {
                CircularProgressIndicator(modifier = Modifier.size(20.dp), color = OellColors.Gold, strokeWidth = 2.dp)
                Spacer(Modifier.width(10.dp))
                Text(text = OellRuntime.statusDetail, style = OellType.body)
            }
            EngineStatus.READY -> Text(text = "Prêt.", style = OellType.body)
            EngineStatus.FAILED -> Text(text = "Échec : ${OellRuntime.statusDetail}", style = OellType.body.copy(color = Warning))
        }
        if (status == EngineStatus.READY && OellRuntime.statusDetail.isNotEmpty()) {
            Spacer(Modifier.height(4.dp))
            Text(text = OellRuntime.statusDetail, style = OellType.cardSubtitle.copy(color = Warning))
        }
        OellRuntime.notice?.let {
            Spacer(Modifier.height(8.dp))
            Text(text = it, style = OellType.cardSubtitle.copy(color = Warning))
        }
        Spacer(Modifier.height(12.dp))
        GlassButton(
            text = if (status == EngineStatus.READY) "Recharger le moteur" else "Charger le moteur",
            onClick = OellRuntime::loadEngine,
            enabled = OellRuntime.model != null && status != EngineStatus.LOADING && OellRuntime.copyProgress == null,
        )
    }
}

package com.oell.app.ui.screens

import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.net.Uri
import android.os.Build
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.oell.app.EngineStatus
import com.oell.app.OellRuntime
import com.oell.app.ui.components.GlassButton
import com.oell.app.ui.components.glass
import com.oell.app.ui.theme.OellColors
import com.oell.app.ui.theme.OellType
import com.oell.engine.DocumentPrompts
import com.oell.engine.DocumentReader
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch

private val Warning = Color(0xFFE5A07A)

/**
 * Vision, étape « Document » : photo ou image choisie → lecture du texte sur l'appareil (Tesseract, après correction de
 * l'éclairage et redressement) → Gemma résume ou explique le texte lu, sans image.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun VisionScreen(onBack: () -> Unit, onOpenChat: () -> Unit, onOpenModels: () -> Unit) {
    val context = LocalContext.current
    val reader = remember { DocumentReader(context) }
    val scope = rememberCoroutineScope()

    var photoUri by rememberSaveable { mutableStateOf<Uri?>(null) }
    var text by rememberSaveable { mutableStateOf("") }
    var stats by rememberSaveable { mutableStateOf("") }
    var error by rememberSaveable { mutableStateOf<String?>(null) }
    var busy by remember { mutableStateOf(false) }
    var selected by rememberSaveable { mutableStateOf<Uri?>(null) }
    var question by rememberSaveable { mutableStateOf("") }

    fun analyze(fast: Boolean) {
        val uri = selected ?: return
        error = null
        busy = true
        scope.launch {
            try {
                val label = "[Photo] " + question.trim().ifEmpty { "Décrire" }
                val refusal = OellRuntime.sendPhoto(reader.jpegForModel(uri), label, DocumentPrompts.photo(question), fast)
                if (refusal == null) onOpenChat() else error = refusal
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                error = "Photo illisible : ${e.message ?: e.javaClass.simpleName}"
            } finally {
                busy = false
            }
        }
    }
    var preview by remember { mutableStateOf<ImageBitmap?>(null) }

    fun start(uri: Uri) {
        selected = uri
        error = null
        text = ""
        stats = ""
        preview = null
        busy = true
        scope.launch {
            try {
                val reading = reader.read(uri)
                text = reading.text
                stats = reading.summary()
                preview = reading.preview.asImageBitmap()
                if (reading.text.isBlank()) {
                    error = "Aucun texte lisible. Cadrez la page bien à plat, sans reflet, sous une lumière douce."
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                error = "Lecture impossible : ${e.message ?: e.javaClass.simpleName}"
            } finally {
                busy = false
            }
        }
    }

    val takePicture = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { saved ->
        OellRuntime.restoreAfterCamera()
        val uri = photoUri
        if (saved && uri != null) start(uri)
    }
    val pickImage = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) start(uri)
    }

    val ready = OellRuntime.status == EngineStatus.READY && !OellRuntime.generating

    Column(modifier = Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 16.dp, vertical = 12.dp)) {
        PageHeader("Vision", "Voyez. Comprenez. Interagissez.", onBack)
        Spacer(Modifier.height(12.dp))

        BoxWithConstraints(modifier = Modifier.weight(1f)) {
        val viewport = maxHeight
        // Tant qu'aucune image n'est choisie, la carte et ses trois boutons occupent tout l'écran.
        val idle = selected == null && !busy && error == null
        Column(
            modifier = Modifier.verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Column(
                modifier = Modifier.fillMaxWidth().heightIn(min = if (idle) viewport else 0.dp)
                    .glass(RoundedCornerShape(16.dp)).padding(18.dp),
                verticalArrangement = if (idle) Arrangement.SpaceEvenly else Arrangement.Top,
            ) {
                Text(text = "Lire un document", style = OellType.cardTitle)
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "Photographiez une page ou choisissez une image : le texte est lu sur l'appareil " +
                        "(Tesseract, français et anglais).",
                    style = OellType.body,
                )
                Spacer(Modifier.height(12.dp))
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    DocumentScanButton(enabled = !busy, onImage = ::start, onProblem = { error = it })
                    GlassButton(
                        text = "Prendre une photo",
                        onClick = {
                            val uri = newPhotoUri(context)
                            photoUri = uri
                            try {
                                OellRuntime.freeMemoryForCamera()
                                takePicture.launch(uri)
                            } catch (e: ActivityNotFoundException) {
                                OellRuntime.restoreAfterCamera()
                                error = "Aucune application photo n'est disponible."
                            }
                        },
                        modifier = Modifier.fillMaxWidth().heightIn(min = 72.dp),
                        enabled = !busy,
                    )
                    GlassButton(
                        text = "Choisir une image",
                        onClick = {
                            pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                        },
                        modifier = Modifier.fillMaxWidth().heightIn(min = 72.dp),
                        enabled = !busy,
                    )
                }
            }

            if (selected != null) {
                Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
                    Text(text = "Analyser la photo (Gemma)", style = OellType.cardTitle)
                    Spacer(Modifier.height(6.dp))
                    OutlinedTextField(
                        value = question,
                        onValueChange = { question = it.take(300) },
                        label = { Text("Votre question (facultative)") },
                        textStyle = OellType.body,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Spacer(Modifier.height(10.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        val can = ready && !busy && OellRuntime.visionReady
                        GlassButton(text = "Analyser", onClick = { analyze(fast = false) }, enabled = can)
                        GlassButton(text = "Rapide", onClick = { analyze(fast = true) }, enabled = can)
                    }
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = if (OellRuntime.status == EngineStatus.LOADING) {
                            "Rechargement du moteur : les boutons reviennent dans un instant."
                        } else if (OellRuntime.visionReady) {
                            "Peut prendre plus d'une minute. La photo n'est pas gardée pour les questions suivantes."
                        } else {
                            "Chargez un modèle et son projecteur mmproj dans Modèles."
                        },
                        style = OellType.footer,
                    )
                }
            }

            if (busy) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    CircularProgressIndicator(modifier = Modifier.size(18.dp), color = OellColors.Gold, strokeWidth = 2.dp)
                    Spacer(Modifier.width(10.dp))
                    Text(text = "Préparation en cours…", style = OellType.cardSubtitle)
                }
            }

            error?.let { Text(text = it, style = OellType.body.copy(color = Warning)) }

            preview?.let { image ->
                Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(10.dp)) {
                    Image(
                        bitmap = image,
                        contentDescription = "Page telle que la lit l'OCR, éclairage corrigé et redressée",
                        modifier = Modifier.fillMaxWidth().heightIn(max = 260.dp),
                        contentScale = ContentScale.Fit,
                    )
                    Spacer(Modifier.height(6.dp))
                    Text(text = "Image lue (éclairage corrigé, redressée)", style = OellType.footer)
                }
            }

            if (text.isNotEmpty()) {
                Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
                    Text(text = "Texte lu", style = OellType.cardTitle)
                    Spacer(Modifier.height(4.dp))
                    Text(text = stats, style = OellType.footer)
                    Spacer(Modifier.height(10.dp))
                    SelectionContainer { Text(text = text, style = OellType.body) }
                    Spacer(Modifier.height(14.dp))
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        GlassButton(text = "Copier", onClick = { copyText(context, text) })
                        GlassButton(
                            text = "Résumer",
                            onClick = {
                                OellRuntime.send(DocumentPrompts.build(text, DocumentPrompts.Task.SUMMARY).prompt)
                                onOpenChat()
                            },
                            enabled = ready,
                        )
                        GlassButton(
                            text = "Expliquer",
                            onClick = {
                                OellRuntime.send(DocumentPrompts.build(text, DocumentPrompts.Task.EXPLAIN).prompt)
                                onOpenChat()
                            },
                            enabled = ready,
                        )
                    }
                    if (text.trim().length > DocumentPrompts.MAX_CHARS) {
                        Spacer(Modifier.height(8.dp))
                        Text(
                            text = "Seuls les ${DocumentPrompts.MAX_CHARS} premiers caractères sont transmis à Gemma " +
                                "(le texte complet reste copiable).",
                            style = OellType.footer,
                        )
                    }
                    if (!ready) {
                        Spacer(Modifier.height(8.dp))
                        if (OellRuntime.status == EngineStatus.LOADING) {
                            Text(text = "Chargement du moteur…", style = OellType.footer)
                        } else if (OellRuntime.status != EngineStatus.READY) {
                            Text(text = "Gemma n'est pas chargé : ouvrez Modèles pour l'utiliser sur ce texte.", style = OellType.footer)
                            Spacer(Modifier.height(8.dp))
                            GlassButton(text = "Ouvrir Modèles", onClick = onOpenModels)
                        }
                    }
                }
            }
        }
        }
    }
}

/** Fichier du cache privé où l'appareil photo écrira, exposé par le FileProvider déclaré dans le manifeste. */
private fun newPhotoUri(context: Context): Uri {
    val dir = File(context.cacheDir, "vision").apply { mkdirs() }
    dir.listFiles()?.forEach { it.delete() }
    val file = File.createTempFile("photo_", ".jpg", dir)
    return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
}

private fun copyText(context: Context, text: String) {
    context.getSystemService(ClipboardManager::class.java)?.setPrimaryClip(ClipData.newPlainText("Texte lu par OELL", text))
    // Android 13 et plus confirme lui-même la copie
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
        Toast.makeText(context, "Texte copié", Toast.LENGTH_SHORT).show()
    }
}

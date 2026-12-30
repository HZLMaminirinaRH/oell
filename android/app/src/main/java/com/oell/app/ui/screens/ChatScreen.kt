package com.oell.app.ui.screens

import android.app.Activity
import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.oell.app.Dictation
import com.oell.app.EngineStatus
import com.oell.app.OellRuntime
import com.oell.app.ui.components.CircuitView
import com.oell.app.ui.components.GlassButton
import com.oell.app.ui.components.glass
import com.oell.app.ui.theme.OellColors
import com.oell.app.ui.theme.OellType
import com.oell.engine.ChatMessage
import com.oell.engine.CircuitBlocks
import com.oell.engine.GenOutcome
import com.oell.engine.LiveCommand
import com.oell.engine.PlainMath
import com.oell.engine.Role
import com.oell.engine.TextStats
import java.util.Locale
import kotlinx.coroutines.delay

private val Warning = Color(0xFFE5A07A)
private val MenuBackground = Color(0xFF241D10)

@Composable
private fun MenuEntry(label: String, onClick: () -> Unit) {
    DropdownMenuItem(text = { Text(text = label, color = OellColors.TextPrimary) }, onClick = onClick)
}

/**
 * Conversation avec le moteur local. La réponse s'écrit au fil de la génération ; en dessous, le débit mesuré, et un
 * bouton « Continuer » quand le plafond de jetons a coupé la réponse.
 *
 * Pincement à deux doigts sur les messages : zoom du texte (voir [ChatZoomState]), 1,0 = rendu d'origine.
 */
@Composable
fun ChatScreen(onBack: () -> Unit, onOpenModels: () -> Unit) {
    var draft by rememberSaveable { mutableStateOf("") }
    val listState = rememberLazyListState()
    val messages = OellRuntime.messages
    val generating = OellRuntime.generating
    val zoom = rememberChatZoom()
    val context = LocalContext.current
    var listening by remember { mutableStateOf(false) }
    var spoken by rememberSaveable { mutableStateOf("fr-FR") }
    var before by remember { mutableStateOf("") }
    var micProblem by remember { mutableStateOf<String?>(null) }
    // Mode « live » : le micro s'ouvre de lui-même après chaque réponse lue.
    var live by rememberSaveable { mutableStateOf(false) }
    var sendNow by remember { mutableStateOf(false) }
    var openedFor by remember { mutableStateOf(-1) }
    var menuOpen by remember { mutableStateOf(false) }
    var confirmClear by remember { mutableStateOf(false) }
    var confirmQuit by remember { mutableStateOf(false) }
    val dictation = remember(context) {
        if (!Dictation.available(context)) {
            null
        } else {
            Dictation(
                context,
                onText = {
                    val (said, send) = if (live) LiveCommand.split(it) else it to false
                    draft = if (before.isBlank()) said else "${before.trimEnd()} $said"
                    if (send) sendNow = true
                },
                onEnd = { problem ->
                    listening = false
                    micProblem = problem
                },
            )
        }
    }
    DisposableEffect(dictation) { onDispose { dictation?.close() } }

    fun listen() {
        OellRuntime.stopVoice()
        before = draft
        micProblem = null
        listening = true
        dictation?.start(spoken)
    }
    val askMicrophone = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) listen() else micProblem = "Sans l'accès au micro, la dictée est impossible."
    }

    LaunchedEffect(live, generating, listening, messages.size) {
        val quiet = live && !generating && !listening && draft.isBlank() && micProblem == null
        // Une seule ouverture par réponse : après un long silence, le micro reste fermé.
        if (quiet && openedFor != messages.size && messages.lastOrNull()?.role != Role.USER &&
            context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        ) {
            delay(800)
            while (OellRuntime.voiceBusy) delay(500)
            openedFor = messages.size
            listen()
        }
    }
    LaunchedEffect(sendNow) {
        if (sendNow) {
            dictation?.close()
            listening = false
            sendNow = false
            OellRuntime.send(draft)
            draft = ""
        }
    }

    // Suit la réponse qui s'écrit : on recale en bas à chaque message et tous les ≈ 120 caractères reçus.
    LaunchedEffect(messages.size, generating, OellRuntime.streamingText.length / 120) {
        val last = messages.size + (if (generating) 1 else 0) - 1
        if (last >= 0) listState.scrollToItem(last, 100_000)
    }

    Column(modifier = Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 16.dp, vertical = 12.dp)) {
        PageHeader("Conversation", "Dialoguez. Analysez. Explorez.", onBack)
        Spacer(Modifier.height(12.dp))

        if (OellRuntime.status != EngineStatus.READY) {
            NotReadyCard(onOpenModels)
        } else {
            LazyColumn(
                state = listState,
                modifier = Modifier.weight(1f).fillMaxWidth().chatPinchZoom(zoom),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                items(messages) { message -> Bubble(message, zoom.factor) }
                if (generating) item { StreamingBubble(OellRuntime.streamingText, zoom.factor) }
                val stats = OellRuntime.lastStats
                if (!generating && stats != null) item { StatsLine(stats, zoom.factor) }
            }
            OellRuntime.chatError?.let {
                Spacer(Modifier.height(6.dp))
                Text(text = "⚠ $it", style = OellType.cardSubtitle.copy(color = Warning))
            }
            OellRuntime.exportInfo?.let {
                Spacer(Modifier.height(6.dp))
                Text(text = it, style = OellType.cardSubtitle)
            }
            Spacer(Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                if (dictation != null && !generating) {
                    GlassButton(
                        text = if (listening) "■ Terminer" else "🎤 Dicter",
                        onClick = {
                            val granted = context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) ==
                                PackageManager.PERMISSION_GRANTED
                            when {
                                listening -> dictation.stop()
                                granted -> listen()
                                else -> askMicrophone.launch(Manifest.permission.RECORD_AUDIO)
                            }
                        },
                    )
                }
                Box {
                    GlassButton(text = "⋯ Plus", onClick = { menuOpen = true })
                    DropdownMenu(
                        expanded = menuOpen,
                        onDismissRequest = { menuOpen = false },
                        containerColor = MenuBackground,
                    ) {
                        if (dictation != null && !generating) {
                            MenuEntry(if (live) "Live ✓" else "Live") {
                                menuOpen = false
                                live = !live
                                openedFor = -1
                                micProblem = null
                                if (live && !OellRuntime.speakReplies) OellRuntime.toggleSpeech()
                                if (!live && listening) dictation.stop()
                                if (live && context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) !=
                                    PackageManager.PERMISSION_GRANTED
                                ) {
                                    askMicrophone.launch(Manifest.permission.RECORD_AUDIO)
                                }
                            }
                        }
                        MenuEntry(if (OellRuntime.speakReplies) "Lire les réponses ✓" else "Lire les réponses") {
                            menuOpen = false
                            OellRuntime.toggleSpeech()
                        }
                        if (dictation != null && !generating && !listening) {
                            MenuEntry(if (spoken == "fr-FR") "Langue de dictée : FR" else "Langue de dictée : EN") {
                                menuOpen = false
                                spoken = if (spoken == "fr-FR") "en-US" else "fr-FR"
                            }
                        }
                        MenuEntry(if (OellRuntime.bubble) "Bulle ✓" else "Bulle") {
                            menuOpen = false
                            OellRuntime.toggleBubble()
                        }
                        MenuEntry(if (OellRuntime.latex) "Formules en LaTeX ✓" else "Formules en LaTeX") {
                            menuOpen = false
                            OellRuntime.toggleLatex()
                        }
                        if (messages.isNotEmpty() && !generating) {
                            HorizontalDivider()
                            MenuEntry("Nouvelle session avec relais") {
                                menuOpen = false
                                dictation?.close()
                                listening = false
                                draft = OellRuntime.newSession()
                            }
                            MenuEntry("Exporter") {
                                menuOpen = false
                                OellRuntime.exportConversation()
                            }
                            MenuEntry("Effacer…") {
                                menuOpen = false
                                confirmClear = true
                            }
                        }
                        HorizontalDivider()
                        MenuEntry("Quitter OELL…") {
                            menuOpen = false
                            confirmQuit = true
                        }
                    }
                }
            }
            if (live && dictation != null && !generating) {
                Text(text = "Live actif : dites « envoie maintenant » ou touchez Envoyer.", style = OellType.footer)
            }
            micProblem?.let { Text(text = "⚠ $it", style = OellType.cardSubtitle.copy(color = Warning)) }
            if (confirmQuit) {
                AlertDialog(
                    onDismissRequest = { confirmQuit = false },
                    title = { Text("Quitter OELL ?") },
                    confirmButton = {
                        TextButton(
                            onClick = {
                                confirmQuit = false
                                dictation?.close()
                                (context as? Activity)?.let(OellRuntime::quit)
                            },
                        ) { Text("Quitter") }
                    },
                    dismissButton = { TextButton(onClick = { confirmQuit = false }) { Text("Annuler") } },
                )
            }
            if (confirmClear) {
                AlertDialog(
                    onDismissRequest = { confirmClear = false },
                    title = { Text("Effacer la conversation ?") },
                    confirmButton = {
                        TextButton(
                            onClick = {
                                confirmClear = false
                                OellRuntime.clearChat()
                            },
                        ) { Text("Effacer") }
                    },
                    dismissButton = { TextButton(onClick = { confirmClear = false }) { Text("Annuler") } },
                )
            }
            Spacer(Modifier.height(10.dp))
            Row(verticalAlignment = Alignment.Bottom) {
                OutlinedTextField(
                    value = draft,
                    onValueChange = { draft = it },
                    modifier = Modifier.weight(1f),
                    enabled = !generating,
                    maxLines = 5,
                    placeholder = { Text(text = "Écrire un message…", color = OellColors.TextMuted) },
                    shape = RoundedCornerShape(24.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = OellColors.TextPrimary,
                        unfocusedTextColor = OellColors.TextPrimary,
                        disabledTextColor = OellColors.TextMuted,
                        cursorColor = OellColors.Gold,
                        focusedBorderColor = OellColors.Gold,
                        unfocusedBorderColor = OellColors.Gold.copy(alpha = 0.4f),
                        disabledBorderColor = OellColors.Gold.copy(alpha = 0.2f),
                        focusedContainerColor = Color.Transparent,
                        unfocusedContainerColor = Color.Transparent,
                        disabledContainerColor = Color.Transparent,
                    ),
                )
                Spacer(Modifier.width(8.dp))
                if (generating) {
                    GlassButton(text = "Arrêter", onClick = OellRuntime::stop)
                } else {
                    GlassButton(
                        text = "Envoyer",
                        enabled = draft.isNotBlank() && !listening,
                        onClick = {
                            OellRuntime.send(draft)
                            draft = ""
                        },
                    )
                }
            }
        }
    }
}

@Composable
private fun NotReadyCard(onOpenModels: () -> Unit) {
    val loading = OellRuntime.status == EngineStatus.LOADING
    Column(modifier = Modifier.fillMaxWidth().glass(RoundedCornerShape(16.dp)).padding(18.dp)) {
        Text(text = if (loading) "Chargement du moteur…" else "Aucun modèle n'est chargé.", style = OellType.cardTitle)
        Spacer(Modifier.height(8.dp))
        Text(
            text = "Choisissez un fichier .gguf, puis chargez le moteur dans l'écran Modèles.",
            style = OellType.body,
        )
        Spacer(Modifier.height(12.dp))
        GlassButton(text = "Ouvrir Modèles", onClick = onOpenModels)
    }
}

@Composable
private fun StreamingBubble(text: String, zoom: Float) {
    val shape = RoundedCornerShape(16.dp)
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Start) {
        Column(modifier = Modifier.fillMaxWidth(0.88f).glass(shape).padding(12.dp)) {
            if (text.isEmpty()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    CircularProgressIndicator(modifier = Modifier.size(18.dp), color = OellColors.Gold, strokeWidth = 2.dp)
                    Spacer(Modifier.width(10.dp))
                    Text(text = "OELL réfléchit…", style = OellType.cardSubtitle.zoomed(zoom))
                }
            } else {
                Text(text = "$text ▌", style = OellType.body.zoomed(zoom))
            }
            if (OellRuntime.thermalHot) {
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "🌡 L'appareil chauffe : le débit est réduit pour le refroidir.",
                    style = OellType.footer.copy(color = Warning).zoomed(zoom),
                )
            }
        }
    }
}

@Composable
private fun StatsLine(stats: GenOutcome, zoom: Float) {
    val minutes = (stats.seconds / 60).toInt()
    val seconds = (stats.seconds % 60).toInt()
    val duration = if (minutes > 0) "$minutes min $seconds s" else "$seconds s"
    val rate = String.format(Locale.FRANCE, "%.1f", stats.tokPerS)
    val paused = if (stats.pausedSeconds >= 1.0) " · pauses thermiques ${stats.pausedSeconds.toInt()} s" else ""
    val heat = listOf("", " · tiède", " · chaud", " · très chaud").getOrElse(stats.tier) { "" }
    val wait = if (stats.firstTokenSeconds >= 1) " · 1er mot après ${stats.firstTokenSeconds.toInt()} s" else ""
    val margin = OellRuntime.headroomSeen
    val room = if (margin.isNaN()) "" else " · marge ${"%.2f".format(margin)}"
    val gone = if (stats.forgotten > 0) " · ${stats.forgotten} anciens messages hors fenêtre" else ""
    Column {
        Text(
            text = "$rate jetons/s · $duration · ${stats.generatedTokens} jetons$paused$wait$heat$room$gone",
            style = OellType.footer.zoomed(zoom),
        )
        if (stats.truncated && !OellRuntime.lastHadPhoto) {
            Spacer(Modifier.height(8.dp))
            GlassButton(text = "Continuer", onClick = OellRuntime::continueAnswer)
        }
    }
}

@Composable
private fun Bubble(message: ChatMessage, zoom: Float) {
    val isUser = message.role == Role.USER
    val shape = RoundedCornerShape(16.dp)
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start,
    ) {
        val base = Modifier.fillMaxWidth(0.88f)
        val styled = if (isUser) {
            base
                .clip(shape)
                .background(OellColors.Gold.copy(alpha = 0.18f), shape)
                .border(1.dp, OellColors.Gold.copy(alpha = 0.5f), shape)
        } else {
            base.glass(shape)
        }
        Column(modifier = styled.padding(12.dp)) {
            SelectionContainer { Text(text = if (OellRuntime.latex) message.content else PlainMath.clean(message.content), style = OellType.body.zoomed(zoom)) }
            val circuits = remember(message.content) { CircuitBlocks.find(message.content) }
            for (block in circuits) CircuitView(block)
            if (!isUser) {
                val words = TextStats.countWords(message.content)
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "$words mots · ${TextStats.pagesLabel(words)} A4",
                    style = OellType.footer.zoomed(zoom),
                )
            }
        }
    }
}

package com.oell.app

import kotlin.system.exitProcess
import com.oell.engine.latexRule
import com.oell.engine.DocumentPrompts
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.provider.Settings
import android.os.SystemClock
import android.provider.OpenableColumns
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.oell.engine.ChatMessage
import com.oell.engine.CircuitBlocks
import com.oell.engine.CircuitDraw
import com.oell.engine.ConversationJournal
import com.oell.engine.ConversationStore
import com.oell.engine.FoundModel
import com.oell.engine.GGUFEngine
import com.oell.engine.GenOutcome
import com.oell.engine.Handoff
import com.oell.engine.ModelFolder
import com.oell.engine.ModelNames
import com.oell.engine.Role
import com.oell.engine.RollingSummary
import com.oell.engine.StorageManager
import com.oell.engine.SystemPrompts
import kotlinx.coroutines.Job
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

enum class EngineStatus { IDLE, LOADING, READY, FAILED }

data class PickedFile(val name: String, val sizeBytes: Long)

/**
 * État partagé de l'application : fichiers choisis, moteur, conversation. Un singleton survit à la rotation de
 * l'écran et à la navigation ; il ne survit pas à la mort du processus (le moteur est alors à recharger, les
 * fichiers choisis sont retrouvés).
 *
 * - Le modèle (≈ 3,8 Go) est lu en place par descripteur de fichier : aucune copie.
 * - Le projecteur de vision (≈ 1 Go) est copié dans le stockage privé, car libmtmd le charge par chemin.
 */
object OellRuntime {
    /** Consigne de base ; le texte épinglé par l'utilisateur (écran Mémoire) y est ajouté, voir [profile]. */
    const val SYSTEM_PROMPT = SystemPrompts.BASE

    private const val PREFS = "oell"
    private const val KEY_MODEL_URI = "model_uri"
    private const val KEY_MODEL_NAME = "model_name"
    private const val KEY_MODEL_SIZE = "model_size"
    private const val KEY_MMPROJ_NAME = "mmproj_name"
    private const val KEY_PROFILE = "profile"
    private const val MMPROJ_FILE = "mmproj.gguf"
    private const val KEY_SPEAK = "speak"
    private const val KEY_AUTOLOAD = "autoload"
    private const val CHAT_FILE = "conversation.json"
    private const val KEY_BUBBLE = "bubble"
    private const val KEY_REMEMBER = "remember"
    private const val KEY_SUMMARIZE = "summarize"
    private const val KEY_LATEX = "latex"
    private const val KEY_SUMMARY = "summary_text"
    private const val KEY_SUMMARIZED = "summary_upto"
    private const val JOURNAL_FILE = "journal.txt"
    private const val KEY_FOLDER = "model_folder"
    private const val MAX_TOKENS = 768
    private const val STREAM_PERIOD_MS = 60L
    private const val THERMAL_PERIOD_MS = 3000L
    private const val THERMAL_FORECAST_S = 10

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var appContext: Context? = null
    private var engine: GGUFEngine? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    var status by mutableStateOf(EngineStatus.IDLE)
        private set
    var statusDetail by mutableStateOf("")
        private set
    var model by mutableStateOf<PickedFile?>(null)
        private set
    var mmproj by mutableStateOf<PickedFile?>(null)
        private set
    var copyProgress by mutableStateOf<Float?>(null)
        private set
    var notice by mutableStateOf<String?>(null)
        private set
    var generating by mutableStateOf(false)
        private set
    var chatError by mutableStateOf<String?>(null)
        private set
    var exportInfo by mutableStateOf<String?>(null)
        private set
    /** Texte de la réponse en cours de génération (rafraîchi ≈ 16 fois par seconde). */
    var streamingText by mutableStateOf("")
        private set
    /** Mesures de la dernière réponse : débit, durée, pauses thermiques, raison d'arrêt. */
    var lastStats by mutableStateOf<GenOutcome?>(null)
        private set
    /** L'appareil chauffe : le débit est volontairement réduit. */
    /** Dernière marge thermique lue (1 = seuil sévère d'Android ; NaN si le téléphone ne la donne pas). */
    var headroomSeen by mutableStateOf(Float.NaN)
        private set
    var thermalHot by mutableStateOf(false)
        private set
    val messages = mutableStateListOf<ChatMessage>()
    /** Lecture des réponses à voix haute (choix mémorisé). */
    var speakReplies by mutableStateOf(false)
        private set
    private var speaker: Speaker? = null
    private var reloadAfterCamera = false
    /** Compte rendu de la dernière fermeture anormale de l'application. */
    var lastExit by mutableStateOf<String?>(null)
        private set
    /** Icône flottante par-dessus les autres applications (choix mémorisé). */
    var bubble by mutableStateOf(false)
        private set
    /** Formules demandées et affichées en code LaTeX (choix de l'utilisateur). */
    var latex by mutableStateOf(false)
        private set
    /** Résumer les échanges qui sortent de la fenêtre (choix de l'utilisateur, désactivé au départ). */
    var summarizeLong by mutableStateOf(false)
        private set
    /** Résumé des échanges sortis de la fenêtre, pour cette conversation. */
    var summary by mutableStateOf("")
        private set
    private var summarized = 0
    /** Se souvenir des conversations (choix de l'utilisateur, désactivé au départ). */
    var remember by mutableStateOf(false)
        private set
    /** Taille du journal, en caractères. */
    var journalSize by mutableStateOf(0)
        private set
    /** Journal tel qu'il était au début de cette conversation : elle n'a pas à se rappeler elle-même. */
    private var archive = ""
    /** Premier message de cette conversation à inscrire au journal. */
    private var journalStart = 0
    private val journalWriter = Dispatchers.IO.limitedParallelism(1)
    /** Les .gguf du dossier choisi. */
    val folderModels = mutableStateListOf<FoundModel>()
    var hasFolder by mutableStateOf(false)
        private set
    var scanning by mutableStateOf(false)
        private set
    /** Le projecteur de vision est chargé et correspond au modèle. */
    var visionReady by mutableStateOf(false)
        private set
    /** La dernière réponse portait sur une photo : la poursuivre sans l'image la ferait inventer. */
    var lastHadPhoto by mutableStateOf(false)
        private set

    private class Photo(val jpeg: ByteArray, val prompt: String, val tokens: Int)

    /** Texte épinglé par l'utilisateur (écran Mémoire) : ajouté au message système de chaque conversation, jamais élagué. */
    var profile by mutableStateOf("")
        private set

    fun init(context: Context) {
        if (appContext != null) return
        val ctx = context.applicationContext
        appContext = ctx
        val prefs = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        profile = SystemPrompts.cleanProfile(prefs.getString(KEY_PROFILE, null).orEmpty())
        speakReplies = prefs.getBoolean(KEY_SPEAK, false)
        latex = prefs.getBoolean(KEY_LATEX, false)
        ExitReport.install(ctx)
        lastExit = runCatching { ExitReport.read(ctx) }.getOrNull()
        bubble = prefs.getBoolean(KEY_BUBBLE, false) && Settings.canDrawOverlays(ctx)
        KeepAliveService.setBubble(bubble)
        remember = prefs.getBoolean(KEY_REMEMBER, false)
        summarizeLong = prefs.getBoolean(KEY_SUMMARIZE, false)
        archive = runCatching { File(ctx.filesDir, JOURNAL_FILE).readText() }.getOrDefault("")
        journalSize = archive.length
        speaker = Speaker(ctx) { problem ->
            speakReplies = false
            chatError = problem
        }.also { it.enabled = speakReplies }
        val uri = prefs.getString(KEY_MODEL_URI, null)?.let(Uri::parse)
        // Un fichier choisi dans le dossier est couvert par l'accès accordé au dossier.
        val stillGranted = uri != null && ctx.contentResolver.persistedUriPermissions.any {
            it.isReadPermission && (it.uri == uri || ModelNames.isInTree(uri.toString(), it.uri.toString()))
        }
        hasFolder = prefs.getString(KEY_FOLDER, null) != null
        if (stillGranted) {
            model = PickedFile(prefs.getString(KEY_MODEL_NAME, null) ?: "modèle.gguf", prefs.getLong(KEY_MODEL_SIZE, 0L))
        }
        val copy = File(ctx.noBackupFilesDir, MMPROJ_FILE)
        if (copy.exists()) {
            mmproj = PickedFile(prefs.getString(KEY_MMPROJ_NAME, null) ?: MMPROJ_FILE, copy.length())
        }
        // La conversation d'avant la fermeture revient ; elle est déjà au journal des souvenirs.
        messages.addAll(ConversationStore.read(File(ctx.filesDir, CHAT_FILE)))
        journalStart = messages.size
        // Le résumé glissant revient avec sa conversation.
        if (messages.isNotEmpty()) {
            summary = prefs.getString(KEY_SUMMARY, null).orEmpty()
            summarized = prefs.getInt(KEY_SUMMARIZED, 0).coerceIn(0, messages.size)
        }
        // Et le moteur se recharge, sauf si le dernier chargement n'a pas abouti.
        if (stillGranted && prefs.getBoolean(KEY_AUTOLOAD, false)) loadEngine()
    }

    /** Enregistre le texte épinglé (nettoyé et limité à [SystemPrompts.MAX_PROFILE_CHARS]) ; un texte vide le retire. */
    fun saveProfile(text: String) {
        val ctx = appContext ?: return
        val clean = SystemPrompts.cleanProfile(text)
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY_PROFILE, clean).apply()
        profile = clean
    }

    /** Rend le service une fois la réponse écrite **et** lue (deux secondes de silence). */
    private fun releaseWhenQuiet() {
        scope.launch {
            var quiet = 0
            while (quiet < 2 && !generating) {
                delay(1000)
                quiet = if (speaker?.speaking == true) 0 else quiet + 1
            }
            if (!generating) KeepAliveService.stop()
        }
    }

    fun toggleSummary() {
        val ctx = appContext ?: return
        summarizeLong = !summarizeLong
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(KEY_SUMMARIZE, summarizeLong).apply()
    }

    private fun isCool(): Boolean {
        val pm = appContext?.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return true
        val headroom = pm.getThermalHeadroom(THERMAL_FORECAST_S)
        return pm.currentThermalStatus < PowerManager.THERMAL_STATUS_MODERATE && !(headroom >= 0.70f)
    }

    /** Condense les messages sortis de la fenêtre. « Arrêter » l'interrompt ; l'ancien résumé est alors gardé. */
    private suspend fun summarizeIfNeeded(e: GGUFEngine, outcome: GenOutcome) {
        if (!summarizeLong || outcome.stop == "Cancelled" || outcome.tooHot || !isCool()) return
        val batch = RollingSummary.next(messages.toList(), summarized, outcome.forgotten) ?: return
        streamingText = "Résumé des anciens échanges… (« Arrêter » pour passer)"
        val watch = scope.launch {
            while (isActive) {
                delay(THERMAL_PERIOD_MS)
                sampleThermal(e)
            }
        }
        val request = RollingSummary.request(summary, batch)
        e.generateStream(request, RollingSummary.MAX_TOKENS) { true }.onSuccess {
            if ((it.stop == "EndOfTurn" || it.stop == "MaxTokens") && it.text.isNotBlank()) {
                summary = it.text.trim()
                summarized = batch.upTo
                saveSummary()
            }
        }
        watch.cancel()
        thermalHot = false
    }

    fun toggleRemember() {
        val ctx = appContext ?: return
        remember = !remember
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(KEY_REMEMBER, remember).apply()
        if (remember && messages.size > journalStart) writeJournal() // la conversation en cours est gardée aussitôt
    }

    /** Efface le journal. Ce qui a déjà été dit n'y reviendra pas. */
    fun forgetConversations() {
        val ctx = appContext ?: return
        archive = ""
        journalSize = 0
        journalStart = messages.size
        scope.launch(journalWriter) { File(ctx.filesDir, JOURNAL_FILE).delete() }
    }

    private fun writeJournal() {
        val ctx = appContext ?: return
        val text = ConversationJournal.build(archive, ConversationJournal.turns(messages.drop(journalStart)))
        journalSize = text.length
        scope.launch(journalWriter) {
            runCatching {
                val part = File(ctx.filesDir, "$JOURNAL_FILE.part")
                part.writeText(text)
                part.renameTo(File(ctx.filesDir, JOURNAL_FILE))
            }
        }
    }

    /** Active ou coupe la bulle ; sans l'autorisation d'Android, ouvre d'abord son réglage. */
    fun toggleLatex() {
        latex = !latex
        appContext?.getSharedPreferences(PREFS, Context.MODE_PRIVATE)?.edit()?.putBoolean(KEY_LATEX, latex)?.apply()
    }

    fun toggleBubble() {
        val ctx = appContext ?: return
        if (!bubble && !Settings.canDrawOverlays(ctx)) {
            chatError = "Autorisez « Superposition » pour OELL, revenez, puis touchez de nouveau « Bulle »."
            val screen = Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${ctx.packageName}"))
            runCatching { ctx.startActivity(screen.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
            return
        }
        bubble = !bubble
        chatError = null
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(KEY_BUBBLE, bubble).apply()
        KeepAliveService.setBubble(bubble)
    }

    /** Fait taire la lecture, pour que le micro n'entende pas l'application. */
    fun stopVoice() {
        speaker?.stop()
    }

    /** La voix lit encore : le mode « live » attend pour ouvrir le micro. */
    val voiceBusy: Boolean get() = speaker?.speaking == true

    /**
     * Enregistre la conversation, l'efface et rend le relais à envoyer dans la nouvelle : vide s'il n'y a rien.
     */
    fun newSession(): String {
        if (generating) return ""
        val relay = Handoff.build(messages.toList(), summary)
        if (relay.isNotEmpty()) {
            exportConversation()
            clearChat()
        }
        return relay
    }

    fun toggleSpeech() {
        val ctx = appContext ?: return
        speakReplies = !speakReplies
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putBoolean(KEY_SPEAK, speakReplies).apply()
        speaker?.enabled = speakReplies
    }

    // ───────────── Choix des fichiers ─────────────

    fun pickFolder(tree: Uri) {
        val ctx = appContext ?: return
        val resolver = ctx.contentResolver
        try {
            resolver.takePersistableUriPermission(tree, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        } catch (e: SecurityException) {
            notice = "L'accès à ce dossier ne peut pas être gardé."
        }
        val prefs = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val old = prefs.getString(KEY_FOLDER, null)
        // L'ancien accès n'est rendu que si le modèle choisi n'en dépend pas.
        if (old != null && old != tree.toString() &&
            !ModelNames.isInTree(prefs.getString(KEY_MODEL_URI, null).orEmpty(), old)
        ) {
            runCatching { resolver.releasePersistableUriPermission(Uri.parse(old), Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        }
        prefs.edit().putString(KEY_FOLDER, tree.toString()).apply()
        hasFolder = true
        scanFolder()
    }

    fun scanFolder() {
        val ctx = appContext ?: return
        val tree = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_FOLDER, null) ?: return
        if (scanning) return
        scanning = true
        scope.launch {
            val result = runCatching { withContext(Dispatchers.IO) { ModelFolder.scan(ctx.contentResolver, Uri.parse(tree)) } }
            scanning = false
            folderModels.clear()
            result
                .onSuccess { folderModels.addAll(it) }
                .onFailure { notice = "Dossier illisible : choisissez-le de nouveau." }
        }
    }

    fun pickModel(uri: Uri) {
        val ctx = appContext ?: return
        try {
            ctx.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        } catch (e: SecurityException) {
            // Le fournisseur ne permet pas de garder l'accès : le fichier reste utilisable jusqu'à la fermeture.
        }
        val info = describe(ctx, uri)
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(KEY_MODEL_URI, uri.toString())
            .putString(KEY_MODEL_NAME, info.name)
            .putLong(KEY_MODEL_SIZE, info.sizeBytes)
            .apply()
        model = info
        notice = null
        unloadEngine()
    }

    fun pickMmproj(uri: Uri) {
        val ctx = appContext ?: return
        if (copyProgress != null) return
        val info = describe(ctx, uri)
        copyProgress = 0f
        notice = null
        scope.launch {
            val result = runCatching { withContext(Dispatchers.IO) { copyToPrivate(ctx, uri, info.sizeBytes) } }
            copyProgress = null
            result
                .onSuccess { bytes ->
                    ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(KEY_MMPROJ_NAME, info.name).apply()
                    mmproj = PickedFile(info.name, bytes)
                    unloadEngine() // à recharger pour prendre le projecteur en compte
                }
                .onFailure { notice = "Copie du projecteur impossible : ${it.message}" }
        }
    }

    private fun describe(ctx: Context, uri: Uri): PickedFile {
        var name = uri.lastPathSegment ?: "fichier"
        var size = 0L
        ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                c.getString(0)?.let { name = it }
                if (!c.isNull(1)) size = c.getLong(1)
            }
        }
        return PickedFile(name, size)
    }

    /** Écrit dans un fichier .part, vérifie la taille, puis renomme : jamais de projecteur à moitié copié. */
    private fun copyToPrivate(ctx: Context, uri: Uri, expectedSize: Long): Long {
        val dir = ctx.noBackupFilesDir
        val part = File(dir, "$MMPROJ_FILE.part")
        val dest = File(dir, MMPROJ_FILE)
        var copied = 0L
        ctx.contentResolver.openInputStream(uri).use { input ->
            requireNotNull(input) { "impossible d'ouvrir le fichier" }
            FileOutputStream(part).use { out ->
                val buffer = ByteArray(1 shl 20)
                var lastReport = 0L
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    out.write(buffer, 0, n)
                    copied += n
                    if (expectedSize > 0 && copied - lastReport >= (16L shl 20)) {
                        lastReport = copied
                        copyProgress = (copied.toFloat() / expectedSize).coerceIn(0f, 1f)
                    }
                }
                out.fd.sync()
            }
        }
        check(expectedSize <= 0 || copied == expectedSize) { "copie incomplète ($copied octets sur $expectedSize)" }
        check(part.renameTo(dest)) { "renommage impossible" }
        return copied
    }

    // ───────────── Moteur ─────────────

    fun loadEngine() {
        val ctx = appContext ?: return
        val uriString = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_MODEL_URI, null) ?: return
        if (status == EngineStatus.LOADING) return
        unloadEngine()
        status = EngineStatus.LOADING
        statusDetail = "Chargement du modèle…"
        val prefs = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        // Faux pendant le chargement : s'il fait tomber l'application, il ne sera pas retenté tout seul.
        prefs.edit().putBoolean(KEY_AUTOLOAD, false).commit()
        scope.launch {
            val e = GGUFEngine(ctx)
            engine = e
            val loaded = e.initEngine(Uri.parse(uriString))
            // Un autre fichier choisi pendant le chargement a fermé ce moteur : ne rien déclarer « Prêt ».
            if (engine !== e) return@launch
            if (loaded.isFailure) {
                e.close()
                engine = null
                fail(loaded.exceptionOrNull())
                return@launch
            }
            val copy = File(ctx.noBackupFilesDir, MMPROJ_FILE)
            var detail = ""
            if (mmproj != null && copy.exists()) {
                statusDetail = "Chargement du projecteur de vision…"
                val vision = e.initVisionProjector(Uri.fromFile(copy))
                visionReady = vision.isSuccess
                if (vision.isFailure) detail = "Projecteur de vision non chargé : ${vision.exceptionOrNull()?.message}"
            }
            // Le chargement a réussi : une fermeture pendant la préparation ne doit pas bloquer le prochain.
            prefs.edit().putBoolean(KEY_AUTOLOAD, true).apply()
            // Une réponse d'un seul jeton, jamais affichée : le démarrage à froid est payé avant la première question.
            statusDetail = "Préparation de la première réponse…"
            sampleThermal(e)
            val warmup = listOf(
                ChatMessage(Role.SYSTEM, latexRule(SystemPrompts.forConversation(profile, emptyList()), latex)),
                ChatMessage(Role.USER, "Bonjour"),
            )
            e.generateStream(warmup, 1) { true }
            thermalHot = false
            if (engine !== e) return@launch
            status = EngineStatus.READY
            statusDetail = detail
        }
    }

    private fun fail(t: Throwable?) {
        status = EngineStatus.FAILED
        statusDetail = t?.message ?: t?.javaClass?.simpleName ?: "erreur inconnue"
    }

    /**
     * L'appareil photo a besoin de mémoire : avec le modèle chargé, Android fermait OELL pendant la prise de vue.
     * Le moteur est mis de côté, puis rechargé au retour par [restoreAfterCamera].
     */
    fun freeMemoryForCamera() {
        if (status == EngineStatus.READY && !generating) {
            reloadAfterCamera = true
            unloadEngine()
        }
    }

    fun restoreAfterCamera() {
        if (reloadAfterCamera) {
            reloadAfterCamera = false
            loadEngine()
        }
    }

    private fun unloadEngine() {
        speaker?.stop()
        engine?.close()
        engine = null
        visionReady = false
        status = EngineStatus.IDLE
        statusDetail = ""
    }

    // ───────────── Conversation ─────────────

    fun send(text: String) {
        val e = engine ?: return
        val clean = text.trim()
        if (status != EngineStatus.READY || generating || clean.isEmpty()) return
        messages.add(ChatMessage(Role.USER, clean))
        generate(e, previous = null)
    }

    /**
     * Fait analyser une photo par Gemma. Rend un message si l'analyse ne peut pas démarrer, sinon `null`.
     * La photo n'est pas gardée : les tours suivants ne voient que le texte de la réponse.
     */
    fun sendPhoto(jpeg: ByteArray, label: String, prompt: String, fast: Boolean): String? {
        val e = engine ?: return "Chargez d'abord le modèle."
        if (status != EngineStatus.READY || generating) return "Le moteur est occupé."
        if (!visionReady) return "Choisissez le projecteur de vision dans Modèles, puis rechargez."
        var hot = false
        val pm = appContext?.getSystemService(Context.POWER_SERVICE) as? PowerManager
        if (pm != null) {
            val heat = pm.currentThermalStatus
            val headroom = pm.getThermalHeadroom(THERMAL_FORECAST_S)
            if (heat >= PowerManager.THERMAL_STATUS_SEVERE || headroom >= 1f) {
                return "Le téléphone est trop chaud pour analyser une photo : laissez-le refroidir."
            }
            hot = heat >= PowerManager.THERMAL_STATUS_MODERATE || headroom >= 0.95f
        }
        messages.add(ChatMessage(Role.USER, label))
        generate(e, previous = null, photo = Photo(jpeg, prompt, if (fast || hot) 140 else 280))
        return null
    }

    /** Poursuit, dans la même bulle, une réponse coupée par le plafond de jetons. */
    fun continueAnswer() {
        val e = engine ?: return
        if (status != EngineStatus.READY || generating || messages.lastOrNull()?.role != Role.ASSISTANT) return
        generate(e, previous = messages.removeAt(messages.lastIndex))
    }

    /** `previous` : réponse à prolonger, déjà retirée de [messages] ; `null` pour une nouvelle réponse. */
    /** Préparation en cours après une photo, et « Arrêter » touché pendant qu'une question l'attend. */
    private var preparation: Job? = null
    private var stopAsked = false

    /**
     * Après une photo, le moteur efface tout son cache : la question suivante relirait toute la conversation.
     * On la lui fait relire tout de suite (un seul jeton, jamais affiché), pendant la lecture de la réponse.
     */
    private fun prepareAfterPhoto(e: GGUFEngine) {
        val history = buildList {
            val asked = messages.filter { it.role == Role.USER }.map { it.content }
            add(ChatMessage(Role.SYSTEM, latexRule(SystemPrompts.forConversation(profile, asked), latex)))
            addAll(messages)
            add(ChatMessage(Role.USER, "Merci")) // question factice : seul ce qui la précède sera réutilisé
        }
        val sent = history.map(::withCircuitNotes).map(SystemPrompts::inItsLanguage)
                .map(::withPhotoNotes)
        val known = summary
        sampleThermal(e)
        preparation = scope.launch {
            e.generateStream(sent, 1, null, 0, "", known) { true }
            thermalHot = false
        }
    }

    private fun generate(e: GGUFEngine, previous: ChatMessage?, photo: Photo? = null) {
        lastHadPhoto = photo != null
        val statsBefore = lastStats
        val start = previous?.content.orEmpty()
        chatError = null
        lastStats = null
        streamingText = start
        generating = true
        stopAsked = false
        saveChat(previous)
        appContext?.let(KeepAliveService::start)
        appContext?.let { ExitReport.note(it, generating = true) }
        // Une reprise se lit à la suite, sans relire ni couper le début.
        val voice = speaker?.begin(start.length, flush = previous == null) ?: 0
        sampleThermal(e)
        val thermalWatch = scope.launch {
            while (isActive) {
                delay(THERMAL_PERIOD_MS)
                sampleThermal(e)
            }
        }
        scope.launch {
            preparation?.join() // son travail sert à cette question
            if (stopAsked) {
                thermalWatch.cancel()
                previous?.let { messages.add(it) }
                lastStats = statsBefore
                streamingText = ""
                generating = false
                saveChat()
                appContext?.let { ExitReport.note(it, generating = false) }
                releaseWhenQuiet()
                return@launch
            }
            val history = buildList {
                val asked = messages.filter { it.role == Role.USER }.map { it.content }
                add(ChatMessage(Role.SYSTEM, latexRule(SystemPrompts.forConversation(profile, asked), latex)))
                addAll(messages)
                previous?.let { add(it) } // en dernier : le moteur la prolonge
                // La bulle montre un libellé court ; le modèle reçoit la consigne complète.
                photo?.let { set(lastIndex, ChatMessage(Role.USER, it.prompt)) }
            }
            val shown = StringBuilder(start)
            var lastPost = 0L
            val memory = if (remember) archive else ""
            val sent = history.map(::withCircuitNotes).map(SystemPrompts::inItsLanguage)
                .map(::withPhotoNotes)
            val result = e.generateStream(sent, MAX_TOKENS, photo?.jpeg, photo?.tokens ?: 0, memory, summary) { piece ->
                shown.append(piece)
                val now = SystemClock.uptimeMillis()
                if (now - lastPost >= STREAM_PERIOD_MS) {
                    lastPost = now
                    val snapshot = shown.toString()
                    mainHandler.post {
                        streamingText = snapshot
                        speaker?.feed(voice, snapshot)
                    }
                }
                true
            }
            thermalWatch.cancel()
            thermalHot = false
            result
                .onSuccess { outcome ->
                    // La suite se colle telle quelle : rogner son début souderait deux mots.
                    val piece = if (previous == null) outcome.text.trimStart() else outcome.text
                    val full = if (piece.isBlank()) start else start + piece
                    // Réponse coupée : ses sauts de ligne finaux servent à la reprise.
                    val kept = if (outcome.truncated) full else full.trimEnd()
                    if (kept.isNotBlank()) messages.add(ChatMessage(Role.ASSISTANT, kept))
                    if (remember) writeJournal()
                    lastStats = outcome
                    speaker?.feed(voice, shown.toString(), last = true)
                    if (outcome.tooHot) chatError = "Génération arrêtée : l'appareil est trop chaud. Laissez-le refroidir."
                }
                .onFailure {
                    previous?.let { answer -> messages.add(answer) }
                    lastStats = statsBefore // garde le bouton « Continuer »
                    chatError = it.message ?: it.javaClass.simpleName
                }
            saveChat()
            result.getOrNull()?.let { summarizeIfNeeded(e, it) }
            streamingText = ""
            generating = false
            appContext?.let { ExitReport.note(it, generating = false) }
            val answered = result.getOrNull()?.let { !it.tooHot && it.stop != "Cancelled" } == true
            if (photo != null && answered && engine === e && isCool()) prepareAfterPhoto(e)
            releaseWhenQuiet()
        }
    }

    /** Transmet au moteur la mesure thermique d'Android : il ralentit puis s'arrête si l'appareil devient trop chaud. */
    private fun sampleThermal(e: GGUFEngine) {
        runCatching {
            val pm = appContext?.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
            val status = pm.currentThermalStatus
            val headroom = pm.getThermalHeadroom(THERMAL_FORECAST_S) // NaN si le téléphone ne la fournit pas
            e.setThermal(status, headroom)
            headroomSeen = headroom
            // L'avertissement n'apparaît que quand le débit baisse vraiment (palier « chaud » et au-delà).
            thermalHot = status >= PowerManager.THERMAL_STATUS_SEVERE || headroom >= 0.95f
        }
    }

    /** Demande du système (manque de mémoire, application en arrière-plan) : libère le projecteur de vision résident. */
    fun onTrimMemory() {
        engine?.trimMemory()
    }

    /** Bouton « Arrêter » : interrompt la génération (le natif rend ce qu'il a produit jusque-là). */
    fun stop() {
        speaker?.stop()
        if (generating && preparation?.isActive == true) stopAsked = true
        engine?.cancelGeneration()
    }

    private fun saveSummary() {
        val ctx = appContext ?: return
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(KEY_SUMMARY, summary)
            .putInt(KEY_SUMMARIZED, summarized)
            .apply()
    }

    private fun saveChat(pending: ChatMessage? = null) {
        val ctx = appContext ?: return
        saveSummary()
        val text = ConversationStore.encode(messages.toList() + listOfNotNull(pending))
        scope.launch(journalWriter) { runCatching { ConversationStore.write(File(ctx.filesDir, CHAT_FILE), text) } }
    }

    /** Ferme vraiment OELL : moteur, service et bulle s'arrêtent ; la conversation est déjà enregistrée. */
    fun quit(activity: Activity) {
        speaker?.stop()
        engine?.cancelGeneration()
        KeepAliveService.stop()
        activity.finishAndRemoveTask()
        scope.launch {
            scope.launch(journalWriter) {}.join() // après les écritures en attente
            delay(700)
            exitProcess(0) // sortie volontaire : pas comptée comme une fermeture anormale
        }
    }

    private fun withPhotoNotes(message: ChatMessage) =
        if (message.role != Role.USER) message else ChatMessage(Role.USER, DocumentPrompts.withoutImage(message.content))

    private fun withCircuitNotes(message: ChatMessage) =
        CircuitBlocks.annotate(message) { block ->
            runCatching { CircuitDraw.render(block).notes }.getOrDefault(emptyList())
        }

    fun clearChat() {
        speaker?.stop()
        // La conversation effacée de l'écran rejoint les souvenirs de la suivante.
        if (remember && messages.size > journalStart) {
            archive = ConversationJournal.build(archive, ConversationJournal.turns(messages.drop(journalStart)))
        }
        journalStart = 0
        summary = ""
        summarized = 0
        messages.clear()
        saveChat()
        lastStats = null
        streamingText = ""
        chatError = null
        exportInfo = null
    }

    /** Écrit la conversation dans Téléchargements/oell (mots et pages A4 dans l'en-tête). */
    fun saveSchema(svg: String) {
        val ctx = appContext ?: return
        scope.launch {
            StorageManager(ctx).exportSchema(svg)
                .onSuccess { exportInfo = "Schéma enregistré dans Téléchargements/oell" }
                .onFailure { exportInfo = "Export impossible : ${it.message}" }
        }
    }

    fun exportConversation() {
        val ctx = appContext ?: return
        if (messages.isEmpty()) return
        val text = messages.joinToString("\n\n") { (if (it.role == Role.USER) "Vous : " else "OELL : ") + it.content }
        scope.launch {
            StorageManager(ctx).exportConversationLog(text)
                .onSuccess { exportInfo = "Journal enregistré dans Téléchargements/oell" }
                .onFailure { exportInfo = "Export impossible : ${it.message}" }
        }
    }
}

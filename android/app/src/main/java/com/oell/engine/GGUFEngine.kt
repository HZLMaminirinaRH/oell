package com.oell.engine

import android.content.Context
import android.net.Uri
import android.util.Log
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.coroutines.cancellation.CancellationException

enum class Role(val wire: String) { SYSTEM("system"), USER("user"), ASSISTANT("assistant") }

data class ChatMessage(val role: Role, val content: String)

/** Reçoit le texte au fil de la génération ; rendre `false` l'interrompt. Appelé par le natif, sur le thread d'inférence. */
fun interface TokenListener {
    fun onToken(piece: String): Boolean
}

/** Issue d'une génération : texte final, raison d'arrêt et mesures. */
data class GenOutcome(
    val text: String,
    /** EndOfTurn, MaxTokens, Cancelled, Guard (boucle de répétition) ou Thermal (appareil trop chaud). */
    val stop: String,
    val promptTokens: Int,
    val generatedTokens: Int,
    val seconds: Double,
    val pausedSeconds: Double,
    val tokPerS: Double,
    val loop: Boolean,
    /** Plus haut palier thermique atteint : 0 frais, 1 tiède, 2 chaud, 3 très chaud. */
    val tier: Int = 0,
    /** Attente avant le premier mot, en secondes. */
    val firstTokenSeconds: Double = 0.0,
    /** Messages les plus anciens qui ne tiennent plus dans la fenêtre de contexte. */
    val forgotten: Int = 0,
) {
    /** La réponse a été coupée par le plafond de jetons : elle peut être poursuivie. */
    val truncated: Boolean get() = stop == "MaxTokens"
    val tooHot: Boolean get() = stop == "Thermal"
}

/**
 * Façade Kotlin du moteur natif (liboell_core).
 *
 * - Tous les appels natifs passent par UN thread dédié : sérialisation naturelle, pas de blocage
 *   du thread principal, pas de verrou à gérer.
 * - Les erreurs natives deviennent des exceptions (capturées dans un [Result]) : un message
 *   d'erreur n'est plus jamais confondu avec une réponse du modèle.
 * - Le handle est un identifiant opaque côté natif : fermer deux fois ou utiliser un handle périmé
 *   lève une exception, sans comportement indéfini.
 */
class GGUFEngine(context: Context) : AutoCloseable {

    // applicationContext : ne retient jamais une Activity
    private val resolver = context.applicationContext.contentResolver

    @Volatile
    private var handle: Long = 0L

    private val worker: ExecutorService = Executors.newSingleThreadExecutor { r -> Thread(r, "oell-inference") }
    private val dispatcher = worker.asCoroutineDispatcher()

    val isLoaded: Boolean get() = handle != 0L

    /**
     * Charge le modèle. [contextSize] et [threads] sont des PLAFONDS : le natif calcule le budget réel
     * d'après la mémoire disponible (0 = automatique). Doit se terminer avant tout appel de génération.
     */
    suspend fun initEngine(modelUri: Uri, contextSize: Int = 4096, threads: Int = 0): Result<Unit> =
        withContext(dispatcher) {
            attempt {
                check(NATIVE_LOADED) { "liboell_core n'a pas pu être chargée (ABI arm64-v8a présente ?)" }
                releaseNative() // pas de fuite si on ré-initialise
                val pfd = resolver.openFileDescriptor(modelUri, "r") ?: error("Impossible d'ouvrir le modèle : $modelUri")
                // detachFd() : la propriété du descripteur passe au natif, qui le ferme (succès ou échec).
                handle = nativeInitEngine(pfd.detachFd(), contextSize, threads)
                Unit
            }
        }

    suspend fun initVisionProjector(mmprojUri: Uri): Result<Unit> =
        withContext(dispatcher) {
            attempt {
                val h = requireHandle()
                val pfd = resolver.openFileDescriptor(mmprojUri, "r") ?: error("Impossible d'ouvrir le projecteur : $mmprojUri")
                check(nativeInitVision(h, pfd.detachFd())) { "Échec du chargement du projecteur mmproj" }
            }
        }

    /** Conversation complète (le natif ajuste l'historique à la fenêtre de contexte). */
    suspend fun generate(messages: List<ChatMessage>, maxTokens: Int = 1024): Result<String> =
        withContext(dispatcher) { attempt { nativeGenerateChat(requireHandle(), toJson(messages), maxTokens) } }

    /**
     * Génération en flux : [onPiece] reçoit chaque morceau de texte dès qu'il est produit (sur le thread d'inférence) ;
     * rendre `false` interrompt. Rend le texte final et les mesures (débit, pauses thermiques, raison d'arrêt).
     */
    suspend fun generateStream(
        messages: List<ChatMessage>,
        maxTokens: Int = 1024,
        image: ByteArray? = null,
        imageTokens: Int = 0,
        memory: String = "",
        summary: String = "",
        onPiece: (String) -> Boolean,
    ): Result<GenOutcome> =
        withContext(dispatcher) {
            attempt {
                val json = nativeGenerateChatStream(
                    requireHandle(), toJson(messages, memory, summary), maxTokens, image, imageTokens, TokenListener(onPiece),
                )
                parseOutcome(json)
            }
        }

    /**
     * À appeler depuis onTrimMemory : libère le projecteur de vision s'il est résident (il se recharge tout seul au
     * prochain tour avec image). Sans effet pendant une génération ; rend `true` si la demande a été traitée.
     */
    fun trimMemory(): Boolean {
        val h = handle
        return h != 0L && nativeUnloadVision(h)
    }

    /**
     * Mesure thermique d'Android (statut, marge prévisionnelle ; NaN si absente) : la génération en cours ralentit,
     * voire s'arrête, quand l'appareil chauffe. Thread-safe, sans attente.
     */
    fun setThermal(status: Int, headroom: Float) {
        val h = handle
        if (h != 0L) nativeSetThermal(h, status, headroom)
    }

    /** Compatibilité avec l'ancienne API : un seul tour. */
    suspend fun generateDirectResponse(prompt: String, systemPrompt: String = "", maxTokens: Int = 1024): Result<String> =
        withContext(dispatcher) { attempt { nativeGenerateText(requireHandle(), prompt, systemPrompt, maxTokens) } }

    suspend fun analyzeImage(imageBytes: ByteArray, prompt: String): Result<String> =
        withContext(dispatcher) { attempt { nativeAnalyzeImage(requireHandle(), imageBytes, prompt) } }

    /** Bouton « Stop » : interrompt la génération en cours (thread-safe, sans attendre). */
    fun cancelGeneration() {
        val h = handle
        if (h != 0L) nativeCancel(h)
    }

    override fun close() {
        cancelGeneration()
        if (!worker.isShutdown) {
            worker.execute { releaseNative() } // la libération des poids ne bloque pas l'appelant
            worker.shutdown()
        }
    }

    private fun releaseNative() {
        val h = handle
        handle = 0L
        if (h != 0L) nativeFreeEngine(h)
    }

    private fun requireHandle(): Long = handle.also { check(it != 0L) { "Moteur oell non chargé" } }

    private fun parseOutcome(json: String): GenOutcome =
        JSONObject(json).let {
            GenOutcome(
                text = it.getString("text"),
                stop = it.getString("stop"),
                promptTokens = it.optInt("promptTokens"),
                generatedTokens = it.optInt("generatedTokens"),
                seconds = it.optDouble("seconds", 0.0),
                pausedSeconds = it.optDouble("pausedSeconds", 0.0),
                tokPerS = it.optDouble("tokPerS", 0.0),
                loop = it.optBoolean("loop"),
                tier = it.optInt("tier"),
                firstTokenSeconds = it.optDouble("first", 0.0),
                forgotten = it.optInt("forgotten"),
            )
        }

    private fun toJson(messages: List<ChatMessage>, memory: String = "", summary: String = ""): String =
        JSONArray().also { arr ->
            messages.forEach { arr.put(JSONObject().put("role", it.role.wire).put("content", it.content)) }
            if (memory.isNotEmpty()) arr.put(JSONObject().put("role", "memory").put("content", memory))
            if (summary.isNotEmpty()) arr.put(JSONObject().put("role", "summary").put("content", summary))
        }.toString()

    private external fun nativeInitEngine(fdModel: Int, contextSize: Int, threads: Int): Long
    private external fun nativeInitVision(handle: Long, fdMmproj: Int): Boolean
    private external fun nativeGenerateText(handle: Long, prompt: String, systemPrompt: String, maxTokens: Int): String
    private external fun nativeGenerateChat(handle: Long, messagesJson: String, maxTokens: Int): String
    private external fun nativeAnalyzeImage(handle: Long, imageBytes: ByteArray, prompt: String): String
    private external fun nativeGenerateChatStream(
        handle: Long, messagesJson: String, maxTokens: Int, image: ByteArray?, imageTokens: Int, listener: TokenListener,
    ): String
    private external fun nativeUnloadVision(handle: Long): Boolean
    private external fun nativeSetThermal(handle: Long, status: Int, headroom: Float)
    private external fun nativeCancel(handle: Long)
    private external fun nativeFreeEngine(handle: Long)

    private companion object {
        const val TAG = "oell_Engine"

        val NATIVE_LOADED: Boolean = try {
            System.loadLibrary("oell_core")
            true
        } catch (e: UnsatisfiedLinkError) {
            Log.e(TAG, "Chargement de liboell_core impossible", e)
            false
        }

        /** Comme runCatching, mais laisse passer l'annulation des coroutines. */
        inline fun <T> attempt(block: () -> T): Result<T> =
            try {
                Result.success(block())
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                Result.failure(e)
            }
    }
}

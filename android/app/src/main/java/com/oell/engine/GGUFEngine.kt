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

    private fun toJson(messages: List<ChatMessage>): String =
        JSONArray().also { arr ->
            messages.forEach { arr.put(JSONObject().put("role", it.role.wire).put("content", it.content)) }
        }.toString()

    private external fun nativeInitEngine(fdModel: Int, contextSize: Int, threads: Int): Long
    private external fun nativeInitVision(handle: Long, fdMmproj: Int): Boolean
    private external fun nativeGenerateText(handle: Long, prompt: String, systemPrompt: String, maxTokens: Int): String
    private external fun nativeGenerateChat(handle: Long, messagesJson: String, maxTokens: Int): String
    private external fun nativeAnalyzeImage(handle: Long, imageBytes: ByteArray, prompt: String): String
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

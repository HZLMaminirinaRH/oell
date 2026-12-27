package com.oell.app

import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.annotation.TargetApi

/**
 * Dictée par la reconnaissance vocale **de l'appareil** (Android 12 et plus) : la voix ne quitte pas le téléphone.
 * Le texte est rendu au fur et à mesure ; rien n'est envoyé sans que l'utilisateur ait pu le relire. Android coupe
 * à la première pause : l'écoute est alors relancée et le texte s'ajoute, jusqu'à « Terminer » ou un long silence,
 * pour laisser le temps de chercher ses mots.
 * À utiliser depuis le fil principal, puis [close].
 */
@TargetApi(Build.VERSION_CODES.S)
class Dictation(
    private val context: Context,
    private val onText: (String) -> Unit,
    private val onEnd: (problem: String?) -> Unit,
) {
    private var recognizer: SpeechRecognizer? = null
    private val main = Handler(Looper.getMainLooper())
    private var retried = false
    private var active = false
    private var listening = false
    private var committed = ""
    private var silences = 0

    /** [language] : « fr-FR » ou « en-US ». */
    fun start(language: String) {
        retried = false
        active = true
        committed = ""
        silences = 0
        listen(language)
    }

    private fun listen(language: String) {
        release()
        val request = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE, language)
            .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            // Certains services l'ignorent : la relance ci-dessous reste la garantie.
            .putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, SILENCE_MS)
        val engine = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
        engine.setRecognitionListener(
            object : RecognitionListener {
                override fun onPartialResults(partialResults: Bundle?) {
                    heard(partialResults)
                }

                override fun onResults(results: Bundle?) {
                    listening = false
                    val said = heard(results)
                    if (said != null) committed = said
                    silences = if (said != null) 0 else silences + 1
                    resumeOrFinish(language, problem = null)
                }

                override fun onError(error: Int) {
                    listening = false
                    when {
                        error == SpeechRecognizer.ERROR_NO_MATCH || error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> {
                            silences++
                            resumeOrFinish(language, problem(error, engine, request).takeIf { committed.isEmpty() })
                        }
                        // Le service vocal se déconnecte parfois au démarrage : un second essai suffit souvent.
                        error == SpeechRecognizer.ERROR_SERVER_DISCONNECTED && !retried -> {
                            retried = true
                            main.postDelayed({ listen(language) }, RETRY_MS)
                        }
                        else -> finish(problem(error, engine, request))
                    }
                }

                override fun onReadyForSpeech(params: Bundle?) = Unit
                override fun onBeginningOfSpeech() = Unit
                override fun onRmsChanged(rmsdB: Float) = Unit
                override fun onBufferReceived(buffer: ByteArray?) = Unit
                override fun onEndOfSpeech() = Unit
                override fun onEvent(eventType: Int, params: Bundle?) = Unit
            },
        )
        recognizer = engine
        listening = true
        engine.startListening(request)
    }

    private fun resumeOrFinish(language: String, problem: String?) {
        if (active && silences < MAX_SILENCES) {
            main.post { listen(language) }
        } else {
            finish(problem)
        }
    }

    private fun finish(problem: String?) {
        active = false
        onEnd(problem)
    }

    /** « Terminer » : le dernier résultat arrive ensuite, ou tout de suite si rien n'est en écoute. */
    fun stop() {
        active = false
        if (listening) {
            recognizer?.stopListening()
        } else {
            release()
            onEnd(null)
        }
    }

    fun close() {
        active = false
        release()
    }

    private fun release() {
        listening = false
        main.removeCallbacksAndMessages(null)
        recognizer?.destroy()
        recognizer = null
    }

    /** Rend tout le texte dicté jusqu'ici, ou `null` si ce résultat n'apporte rien. */
    private fun heard(results: Bundle?): String? {
        val best = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
        if (best.isNullOrBlank()) return null
        val all = if (committed.isEmpty()) best else "$committed $best"
        onText(all)
        return all
    }

    private fun problem(error: Int, engine: SpeechRecognizer, request: Intent): String = when (error) {
        SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT ->
            "Je n'ai rien reconnu : réessayez, plus près du micro."
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Autorisez le micro pour OELL."
        SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE, SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                engine.triggerModelDownload(request)
                "Cette langue n'est pas encore sur le téléphone : son téléchargement est demandé, réessayez ensuite."
            } else {
                "Installez cette langue hors ligne dans les réglages de saisie vocale."
            }
        SpeechRecognizer.ERROR_SERVER_DISCONNECTED ->
            "Le service vocal d'Android s'est interrompu, peut-être faute de mémoire : réessayez."
        else -> "La dictée s'est arrêtée (code $error)."
    }

    companion object {
        private const val RETRY_MS = 700L
        private const val SILENCE_MS = 5000L

        /** Écoutes d'affilée sans un mot avant d'abandonner. */
        private const val MAX_SILENCES = 4
        fun available(context: Context): Boolean =
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && SpeechRecognizer.isOnDeviceRecognitionAvailable(context)
    }
}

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
    private var active = false
    private var listening = false
    private var committed = ""
    private var silences = 0
    private var failures = 0
    private var language = "fr-FR"

    private val request: Intent
        get() = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE, language)
            .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            // Certains services l'ignorent : la relance reste la garantie.
            .putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, SILENCE_MS)

    private val listener = object : RecognitionListener {
        override fun onPartialResults(partialResults: Bundle?) {
            heard(partialResults)
        }

        override fun onResults(results: Bundle?) {
            listening = false
            failures = 0
            val said = heard(results)
            if (said != null) committed = said
            silences = if (said != null) 0 else silences + 1
            resumeOrFinish(problem = null)
        }

        override fun onError(error: Int) {
            listening = false
            when (error) {
                SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> {
                    silences++
                    resumeOrFinish(problem(error).takeIf { committed.isEmpty() })
                }
                // Coupure passagère du service vocal : on repart d'un reconnaisseur neuf, après une courte attente.
                SpeechRecognizer.ERROR_SERVER_DISCONNECTED, SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> {
                    release()
                    failures++
                    if (active && failures <= MAX_FAILURES) {
                        main.postDelayed(::listen, RETRY_MS * failures)
                    } else {
                        // Le texte déjà dicté est là : pas d'alerte pour une coupure en fin de parole.
                        finish(problem(error).takeIf { committed.isEmpty() })
                    }
                }
                else -> finish(problem(error))
            }
        }

        override fun onReadyForSpeech(params: Bundle?) = Unit
        override fun onBeginningOfSpeech() = Unit
        override fun onRmsChanged(rmsdB: Float) = Unit
        override fun onBufferReceived(buffer: ByteArray?) = Unit
        override fun onEndOfSpeech() = Unit
        override fun onEvent(eventType: Int, params: Bundle?) = Unit
    }

    /** [language] : « fr-FR » ou « en-US ». */
    fun start(language: String) {
        release()
        this.language = language
        active = true
        committed = ""
        silences = 0
        failures = 0
        listen()
    }

    /** Le même reconnaisseur sert d'une pause à l'autre : le recréer à chaque fois le faisait se déconnecter. */
    private fun listen() {
        val engine = recognizer ?: SpeechRecognizer.createOnDeviceSpeechRecognizer(context).also {
            it.setRecognitionListener(listener)
            recognizer = it
        }
        listening = true
        engine.startListening(request)
    }

    private fun resumeOrFinish(problem: String?) {
        if (active && silences < MAX_SILENCES) {
            main.postDelayed(::listen, PAUSE_MS)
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

    private fun problem(error: Int): String = when (error) {
        SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT ->
            "Je n'ai rien reconnu : réessayez, plus près du micro."
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Autorisez le micro pour OELL."
        SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE, SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                recognizer?.triggerModelDownload(request)
                "Cette langue n'est pas encore sur le téléphone : son téléchargement est demandé, réessayez ensuite."
            } else {
                "Installez cette langue hors ligne dans les réglages de saisie vocale."
            }
        SpeechRecognizer.ERROR_SERVER_DISCONNECTED ->
            "Le service vocal d'Android s'est interrompu : touchez « Dicter » pour réessayer."
        else -> "La dictée s'est arrêtée (code $error)."
    }

    companion object {
        private const val RETRY_MS = 700L
        private const val PAUSE_MS = 300L
        private const val MAX_FAILURES = 3
        private const val SILENCE_MS = 5000L

        /** Écoutes d'affilée sans un mot avant d'abandonner. */
        private const val MAX_SILENCES = 4
        fun available(context: Context): Boolean =
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && SpeechRecognizer.isOnDeviceRecognitionAvailable(context)
    }
}

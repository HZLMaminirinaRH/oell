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
 * Le texte est rendu au fur et à mesure ; rien n'est envoyé sans que l'utilisateur ait pu le relire.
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

    /** [language] : « fr-FR » ou « en-US ». */
    fun start(language: String) {
        retried = false
        listen(language)
    }

    private fun listen(language: String) {
        close()
        val request = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE, language)
            .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        val engine = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
        engine.setRecognitionListener(
            object : RecognitionListener {
                override fun onPartialResults(partialResults: Bundle?) = heard(partialResults)

                override fun onResults(results: Bundle?) {
                    heard(results)
                    onEnd(null)
                }

                override fun onError(error: Int) {
                    // Le service vocal se déconnecte parfois au démarrage : un second essai suffit souvent.
                    if (error == SpeechRecognizer.ERROR_SERVER_DISCONNECTED && !retried) {
                        retried = true
                        main.postDelayed({ listen(language) }, RETRY_MS)
                    } else {
                        onEnd(problem(error, engine, request))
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
        engine.startListening(request)
    }

    /** Fin de la prise de parole : le résultat final arrive ensuite. */
    fun stop() {
        recognizer?.stopListening()
    }

    fun close() {
        main.removeCallbacksAndMessages(null)
        recognizer?.destroy()
        recognizer = null
    }

    private fun heard(results: Bundle?) {
        val best = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
        if (!best.isNullOrBlank()) onText(best)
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
        fun available(context: Context): Boolean =
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && SpeechRecognizer.isOnDeviceRecognitionAvailable(context)
    }
}

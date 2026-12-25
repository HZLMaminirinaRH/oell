package com.oell.app

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.Voice
import com.oell.engine.SpeechText
import java.util.Locale

/**
 * Lit les réponses avec la synthèse vocale de l'appareil. Seules les voix hors ligne sont employées : le texte ne
 * quitte pas le téléphone par ce chemin. À utiliser depuis le fil principal.
 */
class Speaker(private val context: Context, private val onProblem: (String) -> Unit) {
    private var tts: TextToSpeech? = null
    private var ready = false
    private var french: Voice? = null
    private var english: Voice? = null
    private val pending = mutableListOf<String>()
    private var session = 0
    private var done = 0

    var enabled = false
        set(value) {
            field = value
            if (value) start() else silence()
        }

    /**
     * Nouvelle réponse, à lire à partir du caractère [offset]. [flush] coupe la lecture précédente.
     * Rend le numéro à passer à [feed].
     */
    fun begin(offset: Int, flush: Boolean): Int {
        if (flush) silence()
        done = offset
        return ++session
    }

    /** [text] : la réponse entière reçue jusqu'ici ; [last] : elle est terminée. */
    fun feed(of: Int, text: String, last: Boolean = false) {
        if (of != session) return
        val end = SpeechText.cut(text, done, last)
        if (end <= done) return
        val chunk = SpeechText.clean(text.substring(done, end))
        done = end
        if (enabled && chunk.isNotEmpty()) say(chunk)
        if (last) session++
    }

    /** La voix lit encore, ou va lire. */
    val speaking: Boolean
        get() = enabled && (pending.isNotEmpty() || tts?.isSpeaking == true)

    /** Arrête la voix ; la réponse en cours ne sera plus lue. */
    fun stop() {
        session++
        silence()
    }

    private fun silence() {
        pending.clear()
        tts?.stop()
    }

    private fun say(chunk: String) {
        val engine = tts
        if (engine != null && ready) {
            // Sans voix anglaise hors ligne, la voix française lit tout.
            val voice = if (SpeechText.isEnglish(chunk)) english ?: french else french
            voice?.let { engine.setVoice(it) }
            engine.speak(chunk, TextToSpeech.QUEUE_ADD, null, "oell-${chunk.hashCode()}")
        } else {
            pending.add(chunk)
        }
    }

    private fun start() {
        if (tts != null) return
        tts = TextToSpeech(context) { status ->
            val engine = tts
            if (status != TextToSpeech.SUCCESS || engine == null) {
                fail("La synthèse vocale de l'appareil ne démarre pas.")
            } else if (!useOfflineVoices(engine)) {
                fail("Aucune voix française hors ligne : installez-la dans les réglages Android (synthèse vocale).")
            } else {
                ready = true
                val waiting = pending.toList()
                pending.clear()
                waiting.forEach(::say)
            }
        }
    }

    /** Retient la meilleure voix hors ligne de chaque langue ; la française est indispensable. */
    private fun useOfflineVoices(engine: TextToSpeech): Boolean =
        runCatching {
            fun best(language: Locale): Voice? = engine.voices.orEmpty()
                .filter {
                    it.locale.language == language.language &&
                        !it.isNetworkConnectionRequired &&
                        TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features
                }
                .maxByOrNull { it.quality }
            val main = best(Locale.FRENCH) ?: error("aucune voix")
            french = main
            english = best(Locale.ENGLISH)
            engine.setVoice(main) == TextToSpeech.SUCCESS
        }.getOrDefault(false)

    private fun fail(message: String) {
        pending.clear()
        tts?.shutdown()
        tts = null
        ready = false
        onProblem(message)
    }
}

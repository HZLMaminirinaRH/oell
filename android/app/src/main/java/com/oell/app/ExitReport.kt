package com.oell.app

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import com.oell.engine.Tombstone
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Pourquoi OELL s'est fermée la dernière fois : Android le retient (depuis la version 11). Les fermetures
 * demandées (geste, réglages, mise à jour) sont ignorées.
 */
internal object ExitReport {
    private const val CRASH_FILE = "plantage.txt"
    private const val KEY_SEEN = "exit_seen_2"
    private const val MAX_TRACE = 1500
    private const val MAX_NATIVE_TRACE = 8 * 1024 * 1024
    private var generating = false
    private var visible = true

    /** Note ce que faisait OELL : Android la rendra avec la raison d'une fermeture. */
    fun note(context: Context, generating: Boolean = this.generating, visible: Boolean = this.visible) {
        this.generating = generating
        this.visible = visible
        val state = (if (generating) "pendant une réponse" else "au repos") +
            if (visible) ", à l'écran" else ", en arrière-plan"
        runCatching {
            context.getSystemService(ActivityManager::class.java)?.setProcessStateSummary(state.encodeToByteArray())
        }
    }

    private fun trace(context: Context, exit: ApplicationExitInfo): String = when (exit.reason) {
        ApplicationExitInfo.REASON_CRASH -> File(context.filesDir, CRASH_FILE).takeIf { it.exists() }?.readText()
        // Android 12 et plus : la trace du plantage natif.
        ApplicationExitInfo.REASON_CRASH_NATIVE -> runCatching {
            exit.traceInputStream?.use { input -> Tombstone.summary(input.readNBytesUpTo(MAX_NATIVE_TRACE)) }
        }.getOrNull()
        else -> null
    }.orEmpty()

    private fun InputStream.readNBytesUpTo(limit: Int): ByteArray {
        val out = ByteArrayOutputStream()
        val buffer = ByteArray(64 * 1024)
        while (out.size() < limit) {
            val n = read(buffer)
            if (n < 0) break
            out.write(buffer, 0, n)
        }
        return out.toByteArray()
    }

    /** Garde la pile d'une erreur Java avant qu'Android ne ferme l'application. */
    fun install(context: Context) {
        val file = File(context.filesDir, CRASH_FILE)
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, error ->
            runCatching { file.writeText(error.stackTraceToString().take(MAX_TRACE)) }
            previous?.uncaughtException(thread, error)
        }
    }

    private fun cause(exit: ApplicationExitInfo): String? = when (exit.reason) {
        ApplicationExitInfo.REASON_LOW_MEMORY -> "Android manquait de mémoire"
        ApplicationExitInfo.REASON_CRASH -> "erreur dans l'application"
        ApplicationExitInfo.REASON_CRASH_NATIVE -> "erreur dans le moteur natif"
        ApplicationExitInfo.REASON_ANR -> "l'application ne répondait plus"
        ApplicationExitInfo.REASON_SIGNALED -> "processus arrêté par le système (signal ${exit.status})"
        ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "trop de ressources utilisées"
        ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "échec au démarrage"
        ApplicationExitInfo.REASON_OTHER -> "fermée par le système"
        else -> null
    }

    /** Le compte rendu de la dernière fermeture anormale, ou `null`. Le même est rendu jusqu'à la suivante. */
    fun read(context: Context): String? {
        val manager = context.getSystemService(ActivityManager::class.java) ?: return null
        // Une mise à jour ferme aussi l'application : on remonte jusqu'à la dernière fermeture anormale.
        val exit = manager.getHistoricalProcessExitReasons(context.packageName, 0, 8)
            .firstOrNull { cause(it) != null } ?: return null
        val date = SimpleDateFormat("dd/MM HH:mm", Locale.FRANCE).format(Date(exit.timestamp))
        val detail = exit.description?.takeIf { it.isNotBlank() }?.let { "\nDétail : $it" }.orEmpty()
        val state = exit.processStateSummary?.decodeToString()?.let { "\nAlors : $it." }.orEmpty()
        val prefs = context.getSharedPreferences("exit", Context.MODE_PRIVATE)
        // La trace n'est lue qu'une fois, puis gardée : Android peut l'effacer.
        if (prefs.getLong(KEY_SEEN, 0L) != exit.timestamp) {
            val trace = trace(context, exit)
            File(context.filesDir, CRASH_FILE).delete()
            prefs.edit().putLong(KEY_SEEN, exit.timestamp).putString("trace", trace).apply()
        }
        val trace = prefs.getString("trace", "").orEmpty()
        return "$date : ${cause(exit)}. Mémoire occupée : ${exit.rss / 1024} Mo.$detail$state" +
            if (trace.isEmpty()) "" else "\n$trace"
    }
}

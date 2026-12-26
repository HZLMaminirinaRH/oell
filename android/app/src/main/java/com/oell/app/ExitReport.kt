package com.oell.app

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Pourquoi OELL s'est fermée la dernière fois : Android le retient (depuis la version 11). Les fermetures
 * demandées (geste, réglages, mise à jour) sont ignorées.
 */
internal object ExitReport {
    private const val CRASH_FILE = "plantage.txt"
    private const val KEY_SEEN = "exit_seen"
    private const val MAX_TRACE = 1500

    /** Garde la pile d'une erreur Java avant qu'Android ne ferme l'application. */
    fun install(context: Context) {
        val file = File(context.filesDir, CRASH_FILE)
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, error ->
            runCatching { file.writeText(error.stackTraceToString().take(MAX_TRACE)) }
            previous?.uncaughtException(thread, error)
        }
    }

    /** Le compte rendu de la dernière fermeture anormale, ou `null`. Le même est rendu jusqu'à la suivante. */
    fun read(context: Context): String? {
        val manager = context.getSystemService(ActivityManager::class.java) ?: return null
        val exit = manager.getHistoricalProcessExitReasons(context.packageName, 0, 1).firstOrNull() ?: return null
        val cause = when (exit.reason) {
            ApplicationExitInfo.REASON_LOW_MEMORY -> "Android manquait de mémoire"
            ApplicationExitInfo.REASON_CRASH -> "erreur dans l'application"
            ApplicationExitInfo.REASON_CRASH_NATIVE -> "erreur dans le moteur natif"
            ApplicationExitInfo.REASON_ANR -> "l'application ne répondait plus"
            ApplicationExitInfo.REASON_SIGNALED -> "processus arrêté par le système (signal ${exit.status})"
            ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "trop de ressources utilisées"
            ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "échec au démarrage"
            ApplicationExitInfo.REASON_OTHER -> "fermée par le système"
            else -> return null
        }
        val date = SimpleDateFormat("dd/MM HH:mm", Locale.FRANCE).format(Date(exit.timestamp))
        val detail = exit.description?.takeIf { it.isNotBlank() }?.let { "\nDétail : $it" }.orEmpty()
        val prefs = context.getSharedPreferences("exit", Context.MODE_PRIVATE)
        val file = File(context.filesDir, CRASH_FILE)
        // La pile gardée n'appartient qu'à la fermeture qui vient d'avoir lieu.
        if (prefs.getLong(KEY_SEEN, 0L) != exit.timestamp) {
            val trace = if (exit.reason == ApplicationExitInfo.REASON_CRASH && file.exists()) file.readText() else ""
            file.delete()
            prefs.edit().putLong(KEY_SEEN, exit.timestamp).putString("trace", trace).apply()
        }
        val trace = prefs.getString("trace", "").orEmpty()
        return "$date : $cause. Mémoire occupée : ${exit.rss / 1024} Mo.$detail" +
            if (trace.isEmpty()) "" else "\n$trace"
    }
}

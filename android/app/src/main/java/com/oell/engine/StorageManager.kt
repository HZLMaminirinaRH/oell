package com.oell.engine

import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.coroutines.cancellation.CancellationException

/**
 * Journaux de conversation dans l'espace partagé : Download/oell/ (visible dans « Fichiers »).
 *
 * Android 11+ (stockage cloisonné) : l'écriture passe par MediaStore.Downloads, la voie officielle :
 * aucune permission de stockage n'est nécessaire pour les fichiers que l'application crée elle-même.
 * L'ancien accès par `File(getExternalStoragePublicDirectory(...))` est déprécié (API 29) et ne
 * garantit l'accès qu'aux fichiers créés par l'installation en cours ; WRITE_EXTERNAL_STORAGE
 * n'apporte plus rien sous Android 11.
 *
 * Les fichiers sont lisibles par l'utilisateur et par les applications qu'il autorise : n'activer
 * l'export qu'avec son consentement explicite.
 */
class StorageManager(context: Context) {

    private val resolver = context.applicationContext.contentResolver

    /** Ajoute une session au journal [fileName] (créé au besoin) ; renvoie l'Uri du fichier. */
    suspend fun exportConversationLog(conversation: String, fileName: String = DEFAULT_LOG_FILE): Result<Uri> {
        val words = TextStats.countWords(conversation)
        val header = "--- SESSION CONVERSATION [${now()}] · $words mots, ${TextStats.pagesLabel(words)} A4 ---"
        return appendToDownloads(fileName, "$header\n$conversation\n\n")
    }

    /** Un fichier SVG par schéma, dans Téléchargements/oell. */
    suspend fun exportSchema(svg: String): Result<Uri> = withContext(Dispatchers.IO) {
        runCatching {
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, "schema-${System.currentTimeMillis()}.svg")
                put(MediaStore.MediaColumns.MIME_TYPE, "image/svg+xml")
                put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/$SUBDIR")
            }
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: error("création impossible")
            resolver.openOutputStream(uri)?.use { it.write(svg.toByteArray(Charsets.UTF_8)) } ?: error("écriture impossible")
            uri
        }
    }

    suspend fun exportVisionResultLog(imagePrompt: String, analysisResult: String): Result<Uri> =
        appendToDownloads(
            VISION_LOG_FILE,
            // buildString plutôt que trimIndent : trimIndent() ne s'applique pas correctement quand
            // le texte interpolé contient plusieurs lignes (l'indentation commune tombe à zéro).
            buildString {
                appendLine("==================================================")
                appendLine("ANALYSE D'IMAGE OELL - [${now()}]")
                appendLine("PROMPT: $imagePrompt")
                appendLine("RÉSULTAT:")
                appendLine(analysisResult)
                appendLine("==================================================")
                appendLine()
            },
        )

    private suspend fun appendToDownloads(fileName: String, content: String): Result<Uri> =
        withContext(Dispatchers.IO) {
            try {
                val name = sanitize(fileName)
                val uri = findExisting(name) ?: create(name) ?: error("Création impossible dans Download/$SUBDIR")
                // "wa" = écriture en ajout
                resolver.openOutputStream(uri, "wa")?.use { it.write(content.toByteArray(Charsets.UTF_8)) }
                    ?: error("Flux de sortie indisponible pour $uri")
                Log.i(TAG, "Journal mis à jour : Download/$SUBDIR/$name")
                Result.success(uri)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Écriture impossible dans Download/$SUBDIR", e)
                Result.failure(e)
            }
        }

    private fun findExisting(name: String): Uri? {
        val collection = MediaStore.Downloads.EXTERNAL_CONTENT_URI
        val selection = "${MediaStore.MediaColumns.DISPLAY_NAME} = ? AND ${MediaStore.MediaColumns.RELATIVE_PATH} = ?"
        val args = arrayOf(name, "${Environment.DIRECTORY_DOWNLOADS}/$SUBDIR/")
        resolver.query(collection, arrayOf(MediaStore.MediaColumns._ID), selection, args, null)?.use { c ->
            if (c.moveToFirst()) return ContentUris.withAppendedId(collection, c.getLong(0))
        }
        return null
    }

    private fun create(name: String): Uri? {
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
            put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/$SUBDIR")
        }
        return resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
    }

    /** Pas de séparateur de chemin ni de caractère exotique : plus de `../` possible. */
    private fun sanitize(fileName: String): String =
        fileName.substringAfterLast('/').replace(UNSAFE_NAME, "_").ifBlank { DEFAULT_LOG_FILE }

    // Locale.ROOT : pas de chiffres arabo-indiens ni de format régional dans les horodatages
    private fun now(): String = TIMESTAMP.format(LocalDateTime.now())

    companion object {
        private const val TAG = "oell_Storage"
        private const val SUBDIR = "oell"
        const val DEFAULT_LOG_FILE = "log_session_ia.txt"
        const val VISION_LOG_FILE = "log_vision_oell.txt"
        private val TIMESTAMP: DateTimeFormatter = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss", Locale.ROOT)
        private val UNSAFE_NAME = Regex("[^A-Za-z0-9._-]")
    }
}

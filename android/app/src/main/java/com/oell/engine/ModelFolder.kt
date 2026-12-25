package com.oell.engine

import android.content.ContentResolver
import android.net.Uri
import android.provider.DocumentsContract

/** Un fichier .gguf trouvé dans le dossier choisi. */
data class FoundModel(val uri: Uri, val name: String, val sizeBytes: Long)

/** Liste les .gguf d'un dossier accordé par le sélecteur d'Android, sous-dossiers compris. */
object ModelFolder {
    private const val MAX_DEPTH = 3
    private const val MAX_FOLDERS = 200

    private val COLUMNS = arrayOf(
        DocumentsContract.Document.COLUMN_DOCUMENT_ID,
        DocumentsContract.Document.COLUMN_DISPLAY_NAME,
        DocumentsContract.Document.COLUMN_SIZE,
        DocumentsContract.Document.COLUMN_MIME_TYPE,
    )

    /** À appeler hors du fil principal. */
    fun scan(resolver: ContentResolver, tree: Uri): List<FoundModel> {
        val found = mutableListOf<FoundModel>()
        val folders = ArrayDeque<Pair<String, Int>>()
        folders.add(DocumentsContract.getTreeDocumentId(tree) to 0)
        var visited = 0
        while (folders.isNotEmpty() && visited < MAX_FOLDERS) {
            val (id, depth) = folders.removeFirst()
            visited++
            val children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, id)
            resolver.query(children, COLUMNS, null, null, null)?.use { row ->
                while (row.moveToNext()) {
                    val child = row.getString(0) ?: continue
                    val name = row.getString(1) ?: continue
                    if (row.getString(3) == DocumentsContract.Document.MIME_TYPE_DIR) {
                        if (depth < MAX_DEPTH) folders.add(child to depth + 1)
                    } else if (ModelNames.isGguf(name)) {
                        val uri = DocumentsContract.buildDocumentUriUsingTree(tree, child)
                        found.add(FoundModel(uri, name, if (row.isNull(2)) 0L else row.getLong(2)))
                    }
                }
            }
        }
        return found.sortedBy { it.name.lowercase() }
    }
}

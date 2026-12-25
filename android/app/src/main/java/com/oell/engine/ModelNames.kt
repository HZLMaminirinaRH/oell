package com.oell.engine

/** Règles sur les noms et les adresses des fichiers de modèles. */
object ModelNames {
    fun isGguf(name: String): Boolean = name.endsWith(".gguf", ignoreCase = true)

    fun isProjector(name: String): Boolean = name.contains("mmproj", ignoreCase = true)

    /** [document] appartient-il au dossier [tree] dont l'accès a été accordé ? */
    fun isInTree(document: String, tree: String): Boolean = document.startsWith("$tree/document/")
}

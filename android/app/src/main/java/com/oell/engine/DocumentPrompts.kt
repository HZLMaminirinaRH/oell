package com.oell.engine

/**
 * Consignes données à Gemma pour travailler sur un texte lu par OCR. Le texte est envoyé seul, sans image : c'est
 * rapide (pas d'encodeur de vision) et cela ne chauffe pas comme l'analyse d'une image.
 */
object DocumentPrompts {
    /** Un ancien tour avec photo : le modèle ne voit plus l'image, il doit le savoir au lieu d'inventer. */
    fun withoutImage(content: String): String = if (!content.startsWith("[Photo] ")) content else
        "$content\n(L'image n'est plus disponible. Si la question suivante demande son contenu exact, " +
            "ne l'invente pas : demande de renvoyer la photo avec la question.)"

    /** Longueur maximale du texte transmis : il doit tenir dans le contexte avec la consigne et la réponse. */
    const val MAX_CHARS = 3000

    /** Fenêtre dans laquelle on cherche une fin de ligne avant de se rabattre sur une fin de mot. */
    private const val LINE_WINDOW = 400

    enum class Task(val instruction: String) {
        SUMMARY("Résume-le en français, en cinq phrases au plus, en recopiant les montants et les dates exactement comme ils sont écrits."),
        EXPLAIN("Explique-le simplement en français, point par point."),
    }

    /** [keptChars] caractères sur [totalChars] sont transmis à Gemma. */
    class Built(val prompt: String, val keptChars: Int, val totalChars: Int) {
        val truncated: Boolean get() = keptChars < totalChars
    }

    /** Consigne d'analyse d'une photo ; sans question, demande une description. */
    fun photo(question: String): String {
        val ask = question.trim().ifEmpty {
            "Décris l'image jointe. Si c'est une page de texte ou un sujet d'exercices, dis de quoi elle traite et " +
                "énumère ses parties ; sinon, dis ce qu'elle montre d'important."
        }
        return "$ask\nAppuie-toi seulement sur ce qui est visible ; si un détail est illisible ou incertain, dis-le. " +
            "Réponds en texte simple, sans LaTeX ni Markdown."
    }

    fun build(text: String, task: Task): Built {
        val clean = text.trim()
        val kept = truncate(clean, MAX_CHARS)
        val note = if (kept.length < clean.length) "\n[Texte coupé : ${kept.length} caractères sur ${clean.length}.]" else ""
        val prompt = "Voici un texte lu par reconnaissance de caractères sur une photo. Il peut contenir des erreurs de " +
            "lecture, et les passages manuscrits sont souvent illisibles : ignore-les. ${task.instruction} " +
            "N'ajoute aucune information qui n'est pas dans le texte : ne déduis ni date précise, ni nom, ni chiffre. " +
            "Réponds en texte brut, sans Markdown ni LaTeX, sans recopier ces consignes ni le texte.\n\nTEXTE LU :\n$kept$note"
        return Built(prompt, kept.length, clean.length)
    }

    /** Coupe [text] à [max] caractères au plus, de préférence en fin de ligne, sinon en fin de mot. */
    fun truncate(text: String, max: Int): String {
        if (text.length <= max) return text
        var end = max
        val lineBreak = text.lastIndexOf('\n', end)
        if (lineBreak > 0 && lineBreak >= end - LINE_WINDOW) {
            end = lineBreak
        } else {
            val space = text.lastIndexOf(' ', end)
            if (space > 0) end = space
        }
        if (end > 0 && text[end - 1].isHighSurrogate()) end -= 1
        return text.substring(0, end).trimEnd()
    }
}

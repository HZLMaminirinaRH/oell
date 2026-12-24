package com.oell.engine

/** Préparation du texte lu à voix haute, au fil de la génération : phrase entière par phrase entière. */
object SpeechText {
    /** Au-delà, on coupe à un espace sans attendre la fin de la phrase. */
    private const val MAX_CHUNK = 400
    private const val ENDS = ".!?…:;"

    /** Fin de ce qui peut être lu à partir de [from] : la dernière phrase terminée, ou tout si [last]. */
    fun cut(text: String, from: Int, last: Boolean): Int {
        if (from >= text.length) return from
        if (last) return text.length
        for (i in text.length - 1 downTo from) {
            val newline = text[i] == '\n'
            val sentence = text[i] in ENDS && i + 1 < text.length && text[i + 1].isWhitespace()
            if (newline || sentence) return i + 1
        }
        if (text.length - from <= MAX_CHUNK) return from
        val space = text.lastIndexOf(' ')
        return if (space > from) space + 1 else from
    }

    /** Retire ce que la voix épellerait : marques Markdown et LaTeX, puces, espaces en trop. */
    fun clean(text: String): String =
        text.replace(Regex("(?m)^\\s*[-•*+]\\s+"), "")
            .replace(Regex("[*_`#$~>|\\\\{}]"), "")
            .replace(Regex("\\s+"), " ")
            .trim()
}

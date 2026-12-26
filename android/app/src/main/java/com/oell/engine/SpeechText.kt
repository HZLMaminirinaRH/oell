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

    private val ENGLISH = setOf(
        "the", "and", "is", "are", "of", "to", "you", "that", "with", "for", "this", "it", "can", "your", "not",
        "be", "have", "what", "how", "will", "here", "thank", "thanks", "hello", "welcome", "why", "where", "when", "who",
        "does", "do", "please", "my",
    )
    private val FRENCH = setOf(
        "le", "la", "les", "et", "est", "des", "de", "un", "une", "vous", "que", "avec", "pour", "ce", "il", "pas",
        "dans", "qui", "je", "au", "du", "en", "sur", "merci", "bonjour",
    )

    /** La phrase est-elle en anglais ? Dans le doute, non : le français est la langue de l'application. */
    fun isEnglish(text: String): Boolean {
        val words = text.lowercase().split(Regex("[^\\p{L}]+")).filter { it.isNotEmpty() }
        val english = words.count { it in ENGLISH }
        return english > 0 && english > words.count { it in FRENCH }
    }

    /** Retire ce que la voix épellerait : marques Markdown et LaTeX, puces, espaces en trop. */
    fun clean(text: String): String =
        text.replace(Regex("(?m)^\\s*[-•*+]\\s+"), "")
            .replace(Regex("[*_`#$~>|\\\\{}]"), "")
            .replace(Regex("\\s+"), " ")
            .trim()
}

package com.oell.engine

import java.util.Locale

/** Statistiques affichées avec une génération et inscrites dans les journaux de conversation. */
object TextStats {
    /** Convention courante : ≈ 300 mots par page A4 (à présenter comme une estimation). */
    const val WORDS_PER_A4_PAGE = 300

    private val separators = Regex("[\\s\\u00A0\\u202F]+")

    /**
     * Nombre de mots. Les jetons sans lettre ni chiffre (« : » après une espace insécable, « — », « » ») ne comptent
     * pas : la typographie française en produit.
     */
    fun countWords(text: String): Int = text.split(separators).count { token -> token.any(Char::isLetterOrDigit) }

    fun a4Pages(words: Int): Double = words.toDouble() / WORDS_PER_A4_PAGE

    /** Par exemple « ≈ 1,5 page » ou « ≈ 3,0 pages ». */
    fun pagesLabel(words: Int): String {
        val pages = a4Pages(words)
        val unit = if (pages < 2.0) "page" else "pages"
        return String.format(Locale.FRANCE, "≈ %.1f %s", pages, unit)
    }
}

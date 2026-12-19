package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DocumentPromptsTest {
    @Test
    fun shortTextIsKeptWhole() {
        val built = DocumentPrompts.build("  Bonjour le monde.  ", DocumentPrompts.Task.SUMMARY)
        assertFalse(built.truncated)
        assertEquals(17, built.keptChars)
        assertEquals(17, built.totalChars)
        assertTrue(built.prompt.contains("---\nBonjour le monde.\n---"))
        assertTrue(built.prompt.contains("Résume-le"))
    }

    @Test
    fun longTextIsCutAtALineBreakWhenOneIsNear() {
        val text = ("a".repeat(99) + "\n").repeat(40) // 40 lignes de 100 caractères
        val cut = DocumentPrompts.truncate(text, 3000)
        assertEquals(2999, cut.length)
        assertTrue(cut.endsWith("a"))
    }

    @Test
    fun longTextWithoutLineBreakIsCutAtAWord() {
        val cut = DocumentPrompts.truncate("mot ".repeat(1500), 3000)
        assertEquals(2999, cut.length)
        assertTrue(cut.endsWith("mot"))
    }

    @Test
    fun cutNeverSplitsASurrogatePair() {
        val text = "x".repeat(2999) + "\uD83D\uDE00" + "y".repeat(100) // l'émoji occupe les indices 2999 et 3000
        val cut = DocumentPrompts.truncate(text, 3000)
        assertEquals(2999, cut.length)
        assertFalse(cut.last().isHighSurrogate())
    }

    @Test
    fun promptNamesTheTaskAndFlagsTruncation() {
        val built = DocumentPrompts.build("mot ".repeat(1500), DocumentPrompts.Task.EXPLAIN)
        assertTrue(built.truncated)
        assertTrue(built.prompt.contains("Explique-le"))
        assertTrue(built.prompt.contains("[Texte coupé : ${built.keptChars} caractères sur ${built.totalChars}.]"))
        assertTrue(built.prompt.length < PROMPT_BOUND)
    }

    private companion object {
        const val PROMPT_BOUND = 3600
    }
}

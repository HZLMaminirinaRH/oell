package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SystemPromptsTest {
    @Test
    fun withoutProfileTheSystemMessageIsTheBasePrompt() {
        assertEquals(SystemPrompts.BASE, SystemPrompts.compose(""))
        assertEquals(SystemPrompts.BASE, SystemPrompts.compose("  \n  "))
    }

    @Test
    fun profileIsAppendedAfterTheBasePrompt() {
        val composed = SystemPrompts.compose("  Étudiant en droit à Madagascar.  ")
        assertTrue(composed.startsWith(SystemPrompts.BASE))
        assertTrue(composed.endsWith("à respecter) :\nÉtudiant en droit à Madagascar."))
    }

    @Test
    fun profileIsCappedWithoutSplittingASurrogatePair() {
        val long = "a".repeat(599) + "\uD83D\uDE00" + "b".repeat(50) // l'émoji occupe les indices 599 et 600
        assertEquals(599, SystemPrompts.cleanProfile(long).length)
    }

    @Test
    fun profileOfExactlyTheLimitIsKept() {
        assertEquals(SystemPrompts.MAX_PROFILE_CHARS, SystemPrompts.cleanProfile("x".repeat(SystemPrompts.MAX_PROFILE_CHARS)).length)
    }

    @Test
    fun basePromptTellsTheModelItsLimitsAndTheCountry() {
        val base = SystemPrompts.BASE
        assertTrue(base.contains("400 mots"))
        assertTrue(base.contains("Madagascar"))
        assertTrue(base.contains("N'invente"))
        assertTrue(base.length < 800)
    }
}

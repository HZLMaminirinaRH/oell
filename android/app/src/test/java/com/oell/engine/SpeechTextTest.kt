package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class SpeechTextTest {
    @Test
    fun onlyWholeSentencesAreReadWhileStreaming() {
        val text = "Bonjour. Voici la sui"
        assertEquals("Bonjour.".length, SpeechText.cut(text, 0, last = false))
        assertEquals(8, SpeechText.cut(text, 8, last = false))
        assertEquals(text.length, SpeechText.cut(text, 8, last = true))
    }

    @Test
    fun aDecimalPointDoesNotEndASentence() {
        assertEquals(0, SpeechText.cut("Il vaut 3.14", 0, last = false))
    }

    @Test
    fun aVeryLongSentenceIsCutAtASpace() {
        val text = "mot ".repeat(150) + "fin"
        assertEquals(text.length - 3, SpeechText.cut(text, 0, last = false))
    }

    @Test
    fun markdownIsNotSpelledOut() {
        assertEquals("Titre un point en gras", SpeechText.clean("## Titre\n- un **point**\n* en `gras`"))
    }
}

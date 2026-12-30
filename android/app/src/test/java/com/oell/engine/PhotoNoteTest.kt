package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PhotoNoteTest {
    @Test
    fun onlyOldPhotoTurnsAreAnnotated() {
        assertEquals("Bonjour", DocumentPrompts.withoutImage("Bonjour"))
        assertTrue(DocumentPrompts.withoutImage("[Photo] Décrire").contains("n'est plus disponible"))
        val prompt = "Consigne : Écris les formules en texte simple (CO2, H2O), sans LaTeX."
        assertEquals(prompt, latexRule(prompt, false))
        assertTrue(latexRule(prompt, true).contains("LaTeX exact"))
    }
}

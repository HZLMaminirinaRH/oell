package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class TextStatsTest {
    @Test
    fun punctuationOnlyTokensAreNotWords() {
        // Espace insécable avant « : » comme en typographie française
        assertEquals(5, TextStats.countWords("Question\u00A0: l'image montre un logo."))
        assertEquals(0, TextStats.countWords("  —  «  »  "))
        assertEquals(0, TextStats.countWords(""))
    }

    @Test
    fun a4PagesFollowTheConvention() {
        assertEquals(1.5, TextStats.a4Pages(450), 1e-9)
    }

    @Test
    fun pagesLabelUsesFrenchDecimalCommaAndPlural() {
        assertEquals("≈ 1,5 page", TextStats.pagesLabel(450))
        assertEquals("≈ 3,0 pages", TextStats.pagesLabel(900))
    }
}

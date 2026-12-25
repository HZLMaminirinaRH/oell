package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class ModelNamesTest {
    @Test
    fun onlyGgufFilesAreListedAndProjectorsAreRecognised() {
        assertEquals(true, ModelNames.isGguf("Gemma.GGUF"))
        assertEquals(false, ModelNames.isGguf("gemma.gguf.part"))
        assertEquals(true, ModelNames.isProjector("mmproj-gemma-4-E4B-it-Q8_0.gguf"))
        assertEquals(false, ModelNames.isProjector("gemma-4-E4B-it-Q3_K_M.gguf"))
    }

    @Test
    fun aDocumentOfTheGrantedFolderStaysReadable() {
        val tree = "content://a/tree/primary%3AModeles"
        assertEquals(true, ModelNames.isInTree("$tree/document/primary%3AModeles%2Fm.gguf", tree))
        assertEquals(false, ModelNames.isInTree("${tree}2/document/x", tree))
    }
}

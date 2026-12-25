package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class ConversationPromptTest {
    private fun speaksOfMadagascar(prompt: String) = prompt.contains("Madagascar")

    @Test
    fun theMadagascarRuleIsOnlySentWhenItIsTheSubject() {
        assertEquals(false, speaksOfMadagascar(SystemPrompts.forConversation("", listOf("Bonjour"))))
        assertEquals(true, speaksOfMadagascar(SystemPrompts.forConversation("", listOf("Le droit malgache"))))
        assertEquals(true, speaksOfMadagascar(SystemPrompts.forConversation("J'habite à Madagascar", emptyList())))
    }
}

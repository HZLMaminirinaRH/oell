package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class CircuitBlocksTest {
    @Test
    fun onlyClosedCircuitBlocksAreDrawn() {
        val answer = "Voici :\n```circuit\nR1 n1 0 1k\n```\n```python\nprint(1)\n```\n```circuit\nC1 n1"
        assertEquals(listOf("R1 n1 0 1k"), CircuitBlocks.find(answer))
    }

    @Test
    fun theDrawingRuleIsSentOnlyForCircuits() {
        assertEquals(true, SystemPrompts.forConversation("", listOf("Dessine le schéma")).contains("```circuit"))
        assertEquals(false, SystemPrompts.forConversation("", listOf("Bonjour")).contains("```circuit"))
    }
}

package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class HandoffTest {
    private val talk = listOf(
        ChatMessage(Role.USER, "Mon mémoire : transformer les ondes perdues en électricité (recten)."),
        ChatMessage(Role.ASSISTANT, "D'accord. " + "x".repeat(2000) + " FIN"),
        ChatMessage(Role.USER, "Détaille la résonance"),
        ChatMessage(Role.ASSISTANT, "Voici la formule."),
    )

    @Test
    fun theGoalAndTheStoppingPointSurviveSeveralRelays() {
        val first = Handoff.build(talk)
        assertEquals(true, first.contains("ondes perdues") && first.contains("Détaille la résonance"))
        assertEquals(true, first.contains("Voici la formule."))
        val second = Handoff.build(listOf(ChatMessage(Role.USER, first), ChatMessage(Role.ASSISTANT, "Suite.")))
        assertEquals(true, second.contains("ondes perdues"))
        assertEquals("", Handoff.build(emptyList()))
    }

    @Test
    fun onlyTheFinalCommandSends() {
        assertEquals("Explique le couplage" to true, LiveCommand.split("Explique le couplage, envoie maintenant."))
        assertEquals(false, LiveCommand.split("Comment envoyer un signal").second)
        assertEquals(false, LiveCommand.split("send now").second)
    }
}

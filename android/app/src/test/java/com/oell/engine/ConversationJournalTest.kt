package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class ConversationJournalTest {
    @Test
    fun turnsAreAddedAndTheOldestLeaveFirst() {
        val first = ConversationJournal.build("", listOf("a" to "b"))
        assertEquals("Question : a\nRéponse : b\n", first)
        val second = ConversationJournal.build(first, listOf("c" to "d"), limit = first.length + 2)
        assertEquals("Question : c\nRéponse : d\n", second)
    }

    @Test
    fun onlyAnsweredQuestionsAreKept() {
        val talk = listOf(
            ChatMessage(Role.USER, "q1"),
            ChatMessage(Role.ASSISTANT, "r1"),
            ChatMessage(Role.USER, "sans réponse"),
        )
        assertEquals(listOf("q1" to "r1"), ConversationJournal.turns(talk))
    }
}

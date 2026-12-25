package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class RollingSummaryTest {
    private val talk = List(10) { ChatMessage(if (it % 2 == 0) Role.USER else Role.ASSISTANT, "m$it " + "x".repeat(2000)) }

    @Test
    fun nothingToDoUntilTwoExchangesHaveLeft() {
        assertEquals(null, RollingSummary.next(talk, 0, 3))
        assertEquals(null, RollingSummary.next(talk, 4, 6))
    }

    @Test
    fun aBatchStaysSmallAndSaysWhereItStopped() {
        val batch = RollingSummary.next(talk, 0, 8)!!
        assertEquals(3, batch.upTo)
        assertEquals(true, batch.text.length <= 4000)
        assertEquals(true, RollingSummary.request("ancien", batch)[1].content.startsWith("Résumé actuel :\nancien"))
    }
}

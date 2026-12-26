package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class ReplyLanguageTest {
    private fun asksEnglish(text: String) =
        SystemPrompts.inItsLanguage(ChatMessage(Role.USER, text)).content.endsWith("(Reply in English.)")

    @Test
    fun anEnglishQuestionIsAnsweredInEnglish() {
        assertEquals(true, asksEnglish("How are you"))
        assertEquals(false, asksEnglish("bonjour"))
        assertEquals(false, asksEnglish("Explique ce code :\nfor x in data: this is not the end"))
    }
}

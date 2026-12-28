package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class PlainMathTest {
    @Test
    fun latexBecomesPlainText() {
        assertEquals("les valeurs de L et C1, soit 10 kΩ", PlainMath.clean("les valeurs de \$\\text{L}\$ et \$C1\$, soit 10 k\$\\Omega\$"))
        assertEquals("f = (1)/(2π√(LC))", PlainMath.clean("\$f = \\frac{1}{2\\pi\\sqrt{LC}}\$"))
    }

    @Test
    fun moneyAndCodeAreLeftAlone() {
        assertEquals("5 \$ et 10 \$", PlainMath.clean("5 \$ et 10 \$"))
        assertEquals("```\necho \$HOME\$\n```", PlainMath.clean("```\necho \$HOME\$\n```"))
    }

    @Test
    fun theModelSeesWhatTheAppComputed() {
        val message = ChatMessage(Role.USER, "```circuit\nR1 n1 0 1k\n```")
        val sent = CircuitBlocks.annotate(message) { listOf("Résonance ≈ 1,01 GHz") }
        assertEquals(true, sent.content.startsWith(message.content) && sent.content.contains("1,01 GHz"))
        assertEquals("Bonjour", CircuitBlocks.annotate(ChatMessage(Role.USER, "Bonjour")) { listOf("x") }.content)
    }

    @Test
    fun limitsAreReadable() {
        assertEquals("lim (x → a) f(x) = L", PlainMath.clean("\$\\lim_{x \\to a} f(x) = L\$"))
        assertEquals("les ε et δ, puis x → ∞", PlainMath.clean("les \$\\varepsilon\$ et \$\\delta\$, puis \$x \\to \\infty\$"))
    }
}

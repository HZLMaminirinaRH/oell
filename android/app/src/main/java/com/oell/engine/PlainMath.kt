package com.oell.engine

/** Rend lisible le LaTeX que le modèle écrit parfois malgré la consigne : « $\text{L}$ » devient « L ». */
object PlainMath {
    private val SYMBOLS = listOf(
        "\\Omega" to "Ω", "\\mu" to "µ", "\\pi" to "π", "\\times" to "×", "\\approx" to "≈", "\\cdot" to "·",
        "\\rightarrow" to "→", "\\leq" to "≤", "\\geq" to "≥", "\\lambda" to "λ", "\\eta" to "η", "\\pm" to "±",
        "\\to" to "→", "\\infty" to "∞", "\\varepsilon" to "ε", "\\epsilon" to "ε", "\\delta" to "δ",
        "\\Delta" to "Δ", "\\le" to "≤", "\\ge" to "≥", "\\neq" to "≠", "\\in" to "∈", "\\int" to "∫",
        "\\sum" to "∑", "\\lim" to "lim", "\\ln" to "ln", "\\log" to "log", "\\exp" to "exp",
        "\\sin" to "sin", "\\cos" to "cos", "\\tan" to "tan", "\\left" to "", "\\right" to "",
    )
    private val TEXT = Regex("\\\\(?:text|mathrm|mathbf|mathbb)\\{([^{}]*)\\}")
    private val FRACTION = Regex("\\\\frac\\{([^{}]*)\\}\\{([^{}]*)\\}")
    private val ROOT = Regex("\\\\sqrt\\{([^{}]*)\\}")
    private val LIMIT = Regex("\\\\lim_\\{([^{}]*)\\}")
    private val INDEX = Regex("_\\{([^{}]*)\\}")

    /** Entre dollars, sans espace au bord : « 5 $ et 10 $ » reste tel quel. */
    private val INLINE = Regex("\\$\\$?(?=\\S)([^$\\n]{1,80}?)(?<=\\S)\\$\\$?")

    fun clean(text: String): String =
        // Les blocs de code (un rang sur deux) ne sont pas touchés : « $ » y a un autre sens.
        text.split("```").mapIndexed { i, part -> if (i % 2 == 1) part else prose(part) }.joinToString("```")

    private fun prose(text: String): String {
        var out = INLINE.replace(text) { it.groupValues[1] }
        out = TEXT.replace(out) { it.groupValues[1] }
        out = ROOT.replace(out) { "√(${it.groupValues[1]})" }
        out = FRACTION.replace(out) { "(${it.groupValues[1]})/(${it.groupValues[2]})" }
        out = LIMIT.replace(out) { "lim (${it.groupValues[1]})" }
        out = INDEX.replace(out) { "_${it.groupValues[1]}" }
        // Le nom entier seulement : « \\le » ne doit pas entamer « \\leq », ni « \\in » « \\infty ».
        for ((latex, symbol) in SYMBOLS) out = out.replace(Regex(Regex.escape(latex) + "(?![A-Za-z])"), symbol)
        return out
    }
}

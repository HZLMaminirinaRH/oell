package com.oell.engine

/** Repère les blocs « circuit » d'un message. */
object CircuitBlocks {
    private val BLOCK = Regex("```[ \\t]*circuit[^\\n]*\\n([\\s\\S]*?)```", RegexOption.IGNORE_CASE)

    fun find(text: String): List<String> = BLOCK.findAll(text).map { it.groupValues[1].trim() }.filter { it.isNotEmpty() }.toList()
}

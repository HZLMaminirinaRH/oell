package com.oell.engine

/** Repère les blocs « circuit » d'un message. */
object CircuitBlocks {
    private val BLOCK = Regex("```[ \\t]*circuit[^\\n]*\\n([\\s\\S]*?)```", RegexOption.IGNORE_CASE)

    /**
     * Joint au message les calculs et remarques que l'application affiche sous le schéma : le modèle ne les voit
     * pas autrement. Dépend du seul message, donc identique d'un tour à l'autre (cache du moteur).
     */
    fun annotate(message: ChatMessage, notesOf: (String) -> List<String>): ChatMessage {
        val notes = find(message.content).flatMap(notesOf)
        if (notes.isEmpty()) return message
        return ChatMessage(message.role, "${message.content}\n[Calculs d'OELL sur ce schéma : ${notes.joinToString(" ")}]")
    }

    fun find(text: String): List<String> = BLOCK.findAll(text).map { it.groupValues[1].trim() }.filter { it.isNotEmpty() }.toList()
}

package com.oell.engine

/** Journal des conversations passées, gardé sur le téléphone ; le moteur y cherche ce qui concerne la question. */
object ConversationJournal {
    /** Séparateur d'échanges, le même que côté moteur. */
    private const val SEPARATOR = "\u001E"
    private const val MAX_QUESTION = 1500
    private const val MAX_ANSWER = 2500
    const val MAX_CHARS = 1_000_000

    /** [archive] suivie des échanges [turns] (question, réponse) ; les plus anciens partent au-delà de [limit]. */
    fun build(archive: String, turns: List<Pair<String, String>>, limit: Int = MAX_CHARS): String {
        val added = turns.map { (question, answer) ->
            "Question : ${question.take(MAX_QUESTION)}\nRéponse : ${answer.take(MAX_ANSWER)}\n"
        }
        val entries = (archive.split(SEPARATOR) + added).filter { it.isNotBlank() }
        var size = 0
        val kept = entries.asReversed().takeWhile {
            size += it.length + 1
            size <= limit
        }
        return kept.asReversed().joinToString(SEPARATOR)
    }

    /** Les couples question, réponse d'une conversation. */
    fun turns(messages: List<ChatMessage>): List<Pair<String, String>> =
        messages.zipWithNext()
            .filter { (a, b) -> a.role == Role.USER && b.role == Role.ASSISTANT }
            .map { (a, b) -> a.content to b.content }
}

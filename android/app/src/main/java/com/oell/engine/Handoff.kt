package com.oell.engine

/**
 * Relais vers une nouvelle conversation, construit sans le modèle : instantané, et rien n'y est reformulé ni perdu
 * de ce que l'utilisateur a demandé (le sujet, ses définitions, ses choix).
 */
object Handoff {
    private const val HEADER = "Reprise d'une discussion précédente."
    private const val MAX_FIRST = 2000
    private const val MAX_QUESTION = 220
    private const val MAX_QUESTIONS = 25
    private const val MAX_END = 700

    fun build(messages: List<ChatMessage>, summary: String = ""): String {
        val asked = messages.filter { it.role == Role.USER }.map { it.content.trim() }
        if (asked.isEmpty()) return ""
        // Le premier message porte le but ; si c'est déjà un relais, il est gardé presque entier.
        val first = asked.first().take(if (asked.first().startsWith(HEADER)) MAX_FIRST else MAX_QUESTION)
        val later = asked.drop(1).takeLast(MAX_QUESTIONS).map { it.replace('\n', ' ').take(MAX_QUESTION) }
        val end = messages.lastOrNull { it.role == Role.ASSISTANT }?.content?.trim().orEmpty()
        return buildString {
            append(HEADER)
            if (summary.isNotBlank()) append("\nRésumé des anciens échanges : ").append(summary.trim())
            append("\nMes messages, dans l'ordre :\n- ").append(first)
            later.forEach { append("\n- ").append(it) }
            if (end.isNotEmpty()) {
                append("\nFin de ta dernière réponse : « ")
                append(if (end.length > MAX_END) "…" + end.takeLast(MAX_END) else end)
                append(" »")
            }
            append("\nRappelle en deux phrases mon but et où nous en sommes, puis propose la suite.")
        }
    }
}

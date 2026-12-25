package com.oell.engine

/** Résumé glissant : ce qui sort de la fenêtre de contexte est condensé par le modèle, par petits lots. */
object RollingSummary {
    /** Messages nouvellement sortis à partir desquels un résumé vaut son coût (deux échanges). */
    const val MIN_BATCH = 4
    const val MAX_TOKENS = 250
    private const val MAX_MESSAGE = 1200
    private const val MAX_INPUT = 4000

    private const val INSTRUCTION =
        "Tu tiens le résumé d'une conversation. Réponds uniquement par le résumé mis à jour, en français, en 120 mots " +
            "au plus, en texte simple : sujets traités, décisions, noms et chiffres utiles. N'ajoute rien."

    /** Le lot à résumer : [upTo] est l'indice du premier message qui n'y est pas. */
    data class Batch(val upTo: Int, val text: String)

    /** [done] messages sont déjà résumés, [forgotten] sont sortis de la fenêtre ; `null` : rien à faire. */
    fun next(messages: List<ChatMessage>, done: Int, forgotten: Int): Batch? {
        val end = minOf(forgotten, messages.size)
        if (end - done < MIN_BATCH) return null
        val text = StringBuilder()
        var upTo = done
        while (upTo < end) {
            val message = messages[upTo]
            val who = if (message.role == Role.USER) "Utilisateur" else "Assistant"
            val line = "$who : ${message.content.take(MAX_MESSAGE)}\n"
            if (text.isNotEmpty() && text.length + line.length > MAX_INPUT) break
            text.append(line)
            upTo++
        }
        return Batch(upTo, text.toString())
    }

    fun request(previous: String, batch: Batch): List<ChatMessage> {
        val before = if (previous.isBlank()) "" else "Résumé actuel :\n$previous\n\n"
        return listOf(
            ChatMessage(Role.SYSTEM, INSTRUCTION),
            ChatMessage(Role.USER, "${before}Nouveaux échanges :\n${batch.text}"),
        )
    }
}

package com.oell.engine

/**
 * Message système envoyé au modèle au début de chaque conversation. Il n'est jamais élagué : ce qu'il contient reste
 * vrai pour le modèle même quand la conversation s'allonge et que les plus anciens échanges sont oubliés.
 */
object SystemPrompts {
    const val BASE =
        "Tu es OELL, un assistant d'intelligence artificielle local. Réponds en français, de façon claire et concise. " +
            "Une réponse tient en 400 mots au plus : si le sujet est vaste, traite un seul volet, complet, puis propose " +
            "la suite. Termine toujours tes phrases. N'invente ni numéro de loi, ni article, ni date, ni chiffre : si tu " +
            "n'es pas sûr, dis-le. Reste sur le sujet de la conversation. Quand l'utilisateur dit « malgache », il parle " +
            "de Madagascar (océan Indien), jamais de la Malaisie. Écris les formules en texte simple (CO2, H2O), sans LaTeX."

    /** Longueur maximale du texte épinglé (≈ 150 jetons) : il est renvoyé au modèle à chaque message. */
    const val MAX_PROFILE_CHARS = 600

    /** Texte épinglé nettoyé : sans espaces de bord, au plus [MAX_PROFILE_CHARS] caractères (sans couper un emoji). */
    fun cleanProfile(text: String): String {
        val trimmed = text.trim()
        if (trimmed.length <= MAX_PROFILE_CHARS) return trimmed
        var end = MAX_PROFILE_CHARS
        if (trimmed[end - 1].isHighSurrogate()) end -= 1
        return trimmed.substring(0, end).trimEnd()
    }

    /** Message système complet : consigne de base, suivie du texte épinglé par l'utilisateur s'il y en a un. */
    fun compose(profile: String): String {
        val pinned = cleanProfile(profile)
        return if (pinned.isEmpty()) BASE else "$BASE\n\nÀ retenir sur l'utilisateur (écrit par lui, à respecter) :\n$pinned"
    }
}

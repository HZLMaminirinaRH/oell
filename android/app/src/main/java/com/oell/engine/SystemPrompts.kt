package com.oell.engine

/**
 * Message système envoyé au modèle au début de chaque conversation. Il n'est jamais élagué : ce qu'il contient reste
 * vrai pour le modèle même quand la conversation s'allonge et que les plus anciens échanges sont oubliés.
 */
object SystemPrompts {
    const val BASE =
        "Tu es OELL, un assistant d'intelligence artificielle local. Réponds en français, ou en anglais si l'utilisateur t'écrit en anglais ou le demande, clairement et brièvement. " +
            "Une réponse tient en 400 mots au plus : si le sujet est vaste, traite un seul volet, complet, puis propose " +
            "la suite. Termine toujours tes phrases. N'invente ni numéro de loi, ni article, ni date, ni chiffre : si tu " +
            "n'es pas sûr, dis-le. Reste sur le sujet de la conversation. Quand l'utilisateur dit « malgache », il parle " +
            "de Madagascar (océan Indien), jamais de la Malaisie. Écris les formules en texte simple (CO2, H2O), sans LaTeX."

    private const val MALAGASY_RULE =
        " Quand l'utilisateur dit « malgache », il parle de Madagascar (océan Indien), jamais de la Malaisie."

    private const val CIRCUIT_RULE =
        "\n\nPour un schéma de circuit, écris la liste des composants dans un bloc ```circuit, une ligne par composant : " +
            "nom type nœud1 nœud2 valeur. Types : antenne, resistance, condensateur, inductance, diode, source. " +
            "La masse est le nœud 0 ; pour une diode, nœud1 est l'anode. Exemple :\n```circuit\n" +
            "ANT1 antenne n1 0\nC1 condensateur n1 n2 10pF\nD1 diode n2 n3 HSMS2850\nR1 resistance n3 0 10k\n```\n" +
            "Pour corriger un schéma, redonne la liste entière."

    private val CIRCUIT_WORDS = listOf("circuit", "schéma", "schema", "rectenna", "recten", "montage électr")

    private const val GREETING_RULE =
        " À une simple salutation, réponds en une ou deux phrases, sans liste ni rappel de ce que tu sais de l'utilisateur." +
            " À un remerciement ou un au revoir, réponds en une phrase courte, sans annoncer de nouveau sujet."

    /**
     * Ajoute « réponds en anglais » à une question posée en anglais : la consigne générale ne suffisait pas quand
     * le profil est en français. Seule la première ligne compte, pour qu'un code collé ne change pas la langue.
     * Dépend du seul message : l'historique reste identique d'un tour à l'autre (cache du moteur).
     */
    fun inItsLanguage(message: ChatMessage): ChatMessage {
        val first = message.content.lineSequence().firstOrNull { it.isNotBlank() }.orEmpty().take(200)
        return if (message.role == Role.USER && SpeechText.isEnglish(first)) {
            ChatMessage(Role.USER, "${message.content}\n\n(Reply in English.)")
        } else {
            message
        }
    }

    /**
     * Message système pour cette conversation. La précision sur Madagascar n'y figure que si l'utilisateur en parle :
     * un petit modèle (Gemma 3 1B) la prenait pour le sujet demandé et répondait « Bonjour » par un exposé.
     */
    fun forConversation(profile: String, userTexts: List<String>): String {
        val full = compose(profile)
        val mentioned = (userTexts + profile).any {
            it.contains("malga", ignoreCase = true) || it.contains("madagas", ignoreCase = true)
        }
        val drawing = userTexts.any { text -> CIRCUIT_WORDS.any { text.contains(it, ignoreCase = true) } }
        val rules = (if (mentioned) full else full.replace(MALAGASY_RULE, "")) + GREETING_RULE
        return if (drawing) rules + CIRCUIT_RULE else rules
    }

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

/** Le choix « Formules en LaTeX » remplace la demande de texte simple de la consigne. */
fun latexRule(prompt: String, latex: Boolean): String = if (!latex) prompt else prompt.replace(
    "Écris les formules en texte simple (CO2, H2O), sans LaTeX.",
    "Écris les formules mathématiques en LaTeX exact, entre des signes dollar.",
)

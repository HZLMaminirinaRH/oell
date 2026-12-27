package com.oell.engine

/** Mode « live » : « envoie maintenant » (ou « send now ») à la fin de la dictée envoie le message. */
object LiveCommand {
    private val SEND = Regex("[\\s,.;!?]*\\b(envoie maintenant|envoyer maintenant|send now)[\\s.!]*$", RegexOption.IGNORE_CASE)

    /** Le message sans la commande, et s'il faut l'envoyer. */
    fun split(dictated: String): Pair<String, Boolean> {
        val found = SEND.find(dictated) ?: return dictated to false
        val message = dictated.substring(0, found.range.first).trim()
        return message to message.isNotEmpty()
    }
}

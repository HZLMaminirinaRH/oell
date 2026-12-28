package com.oell.engine

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** La conversation en cours, gardée dans l'application : Android peut fermer OELL à tout moment. */
object ConversationStore {
    fun encode(messages: List<ChatMessage>): String =
        JSONArray().also { array ->
            messages.forEach { array.put(JSONObject().put("r", it.role.name).put("c", it.content)) }
        }.toString()

    fun write(file: File, text: String) {
        val part = File(file.path + ".part")
        part.writeText(text)
        part.renameTo(file)
    }

    /** Vide si le fichier manque ou est illisible. */
    fun read(file: File): List<ChatMessage> =
        runCatching {
            val array = JSONArray(file.readText())
            List(array.length()) {
                val message = array.getJSONObject(it)
                ChatMessage(Role.valueOf(message.getString("r")), message.getString("c"))
            }
        }.getOrDefault(emptyList())
}

package com.oell.engine

/**
 * L'essentiel de la trace d'un plantage natif, telle qu'Android la rend (protobuf « tombstone ») : signal, message
 * d'arrêt et pile du fil fautif. Lecture tolérante : ce qui est illisible est simplement omis.
 */
object Tombstone {
    private const val TID = 6
    private const val SIGNAL = 10
    private const val ABORT = 14
    private const val THREADS = 16

    private class Field(val number: Int, val value: Long, val bytes: ByteArray?) {
        val text get() = bytes?.decodeToString().orEmpty()
    }

    private fun fields(data: ByteArray): List<Field> {
        val out = mutableListOf<Field>()
        var at = 0

        fun varint(): Long {
            var result = 0L
            var shift = 0
            while (at < data.size && shift < 64) {
                val byte = data[at++].toInt()
                result = result or ((byte and 0x7f).toLong() shl shift)
                if (byte and 0x80 == 0) break
                shift += 7
            }
            return result
        }
        while (at < data.size) {
            val key = varint()
            val number = (key ushr 3).toInt()
            when ((key and 7).toInt()) {
                0 -> out.add(Field(number, varint(), null))
                1 -> at += 8
                2 -> {
                    val length = varint()
                    if (length < 0 || length > data.size - at) return out
                    out.add(Field(number, 0, data.copyOfRange(at, at + length.toInt())))
                    at += length.toInt()
                }
                5 -> at += 4
                else -> return out
            }
        }
        return out
    }

    private fun List<Field>.one(number: Int) = firstOrNull { it.number == number }

    private fun frame(data: ByteArray): String {
        val f = fields(data)
        val library = f.one(6)?.text.orEmpty().substringAfterLast('/').substringAfterLast('!')
        val function = f.one(4)?.text.orEmpty()
        val place = if (function.isEmpty()) "+0x" + (f.one(1)?.value ?: 0).toString(16) else " $function"
        return library + place
    }

    fun summary(data: ByteArray, maxFrames: Int = 12): String {
        val top = fields(data)
        val lines = mutableListOf<String>()
        top.one(SIGNAL)?.bytes?.let { signal ->
            val f = fields(signal)
            lines.add("${f.one(2)?.text.orEmpty()} ${f.one(4)?.text.orEmpty()}".trim())
        }
        top.one(ABORT)?.text?.takeIf { it.isNotBlank() }?.let { lines.add(it.trim().take(300)) }
        val tid = top.one(TID)?.value
        // La table des fils : une entrée par fil, clé (1) = numéro, valeur (2) = le fil.
        val crashed = top.filter { it.number == THREADS }.mapNotNull { it.bytes }.map(::fields)
            .firstOrNull { it.one(1)?.value == tid }?.one(2)?.bytes
        if (crashed != null) {
            val thread = fields(crashed)
            thread.one(2)?.text?.let { lines.add("fil « $it »") }
            thread.filter { it.number == 4 }.mapNotNull { it.bytes }.take(maxFrames)
                .forEachIndexed { i, bytes -> lines.add("#$i ${frame(bytes)}") }
        }
        return lines.joinToString("\n")
    }
}

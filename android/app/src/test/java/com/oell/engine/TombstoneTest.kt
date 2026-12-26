package com.oell.engine

import org.junit.Assert.assertEquals
import org.junit.Test

class TombstoneTest {
    private fun varint(value: Long): ByteArray {
        var v = value
        val out = mutableListOf<Byte>()
        while (v >= 0x80) {
            out.add(((v and 0x7f) or 0x80).toByte())
            v = v ushr 7
        }
        out.add(v.toByte())
        return out.toByteArray()
    }

    private fun number(field: Int, value: Long) = varint(field.toLong() shl 3) + varint(value)

    private fun bytes(field: Int, data: ByteArray) =
        varint((field.toLong() shl 3) or 2) + varint(data.size.toLong()) + data

    private fun text(field: Int, value: String) = bytes(field, value.encodeToByteArray())

    @Test
    fun theSignalAndTheStackOfTheCrashedThreadAreKept() {
        val signal = text(2, "SIGSEGV") + text(4, "SEGV_MAPERR")
        val named = number(1, 300) + text(4, "abort") + text(6, "/apex/lib64/libc.so")
        val bare = number(1, 0x1a2b) + text(6, "/data/app/base.apk!liboell_core.so")
        val thread = text(2, "oell-gen") + bytes(4, named) + bytes(4, bare)
        val trace = number(6, 42) + bytes(10, signal) + bytes(16, number(1, 7) + bytes(2, text(2, "autre"))) +
            bytes(16, number(1, 42) + bytes(2, thread))
        assertEquals(
            "SIGSEGV SEGV_MAPERR\nfil « oell-gen »\n#0 libc.so abort\n#1 liboell_core.so+0x1a2b",
            Tombstone.summary(trace),
        )
    }

    @Test
    fun aDamagedTraceGivesNothingRatherThanFailing() {
        assertEquals("", Tombstone.summary(byteArrayOf(0x52, 0x7f, 1)))
    }
}

package com.oell.engine

/**
 * Prétraitement des photos de documents avant l'OCR : correction de l'éclairage, puis redressement du texte.
 * Le travail est fait en Rust (`oell_core::ocrprep`) ; ici, seulement le pont JNI.
 */
object OcrPrep {
    init {
        System.loadLibrary("oell_core")
    }

    /** [gray] : `width × height` octets de niveaux de gris ; [angleDeg] : inclinaison corrigée (positive : les lignes descendaient). */
    class Result(val gray: ByteArray, val angleDeg: Float)

    /** Pont JNI (`Java_com_oell_engine_OcrPrep_nativePrepare`) : à ne pas appeler directement, voir [prepare]. */
    @JvmStatic
    external fun nativePrepare(src: ByteArray, width: Int, height: Int, dst: ByteArray): Float

    /** [gray] : niveaux de gris, ligne par ligne (`width × height` octets). Lève une exception si la taille est incohérente. */
    fun prepare(gray: ByteArray, width: Int, height: Int): Result {
        val out = ByteArray(gray.size)
        val angle = nativePrepare(gray, width, height, out)
        return Result(out, angle)
    }
}

package com.oell.engine

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import com.googlecode.tesseract.android.TessBaseAPI
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.util.Locale
import kotlin.math.max
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Lecture d'une photo de document : décodage (orientation EXIF corrigée), prétraitement en Rust (éclairage, redressement),
 * puis reconnaissance par Tesseract (français et anglais). Tout se passe sur l'appareil, une lecture à la fois.
 */
class DocumentReader(context: Context) {
    private val appContext = context.applicationContext

    /** Résultat d'une lecture. [preview] : l'image que voit l'OCR, réduite pour l'affichage. */
    class Reading(
        val text: String,
        val confidence: Int,
        val angleDeg: Float,
        val width: Int,
        val height: Int,
        val preview: Bitmap,
        val decodeMs: Long,
        val prepMs: Long,
        val ocrMs: Long,
    ) {
        val words: Int get() = TextStats.countWords(text)

        fun summary(): String {
            val tilt = if (angleDeg == 0f) "texte droit" else "inclinaison corrigée ${decimal("%+.1f", angleDeg.toDouble())}°"
            return "$words mots · ${TextStats.pagesLabel(words)} A4 · confiance $confidence % · $tilt · ${width}×$height px · " +
                "décodage ${seconds(decodeMs)} s, redressement ${seconds(prepMs)} s, lecture ${seconds(ocrMs)} s"
        }
    }

    suspend fun read(uri: Uri): Reading = withContext(Dispatchers.Default) { lock.withLock { readBlocking(uri) } }

    private fun readBlocking(uri: Uri): Reading {
        val t0 = System.nanoTime()
        val bitmap = decode(uri)
        val width = bitmap.width
        val height = bitmap.height
        val gray = toGray(bitmap)
        bitmap.recycle()
        val t1 = System.nanoTime()
        val prepared = OcrPrep.prepare(gray, width, height)
        val t2 = System.nanoTime()
        val (text, confidence) = recognize(prepared.gray, width, height)
        val t3 = System.nanoTime()
        return Reading(
            text = text.trim(),
            confidence = confidence,
            angleDeg = prepared.angleDeg,
            width = width,
            height = height,
            preview = preview(prepared.gray, width, height),
            decodeMs = millis(t0, t1),
            prepMs = millis(t1, t2),
            ocrMs = millis(t2, t3),
        )
    }

    /** La photo remise à l'endroit, réduite et recodée en JPEG : ce que le moteur de vision sait lire. */
    suspend fun jpegForModel(uri: Uri): ByteArray = withContext(Dispatchers.Default) {
        val full = decode(uri)
        val scale = MODEL_SIDE.toFloat() / max(full.width, full.height)
        val small = if (scale < 1f) {
            Bitmap.createScaledBitmap(full, (full.width * scale).toInt(), (full.height * scale).toInt(), true)
        } else {
            full
        }
        val out = ByteArrayOutputStream()
        small.compress(Bitmap.CompressFormat.JPEG, 90, out)
        if (small !== full) small.recycle()
        full.recycle()
        out.toByteArray()
    }

    /** Décode l'image sans dépasser [MAX_SIDE] pixels de côté, orientation EXIF appliquée. */
    private fun decode(uri: Uri): Bitmap {
        val resolver = appContext.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) throw IOException("image illisible")

        val longSide = max(bounds.outWidth, bounds.outHeight)
        var sample = 1
        while (longSide / (sample * 2) >= MAX_SIDE) sample *= 2
        val options = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, options) }
            ?: throw IOException("décodage impossible")

        val matrix = orientation(uri)
        val scale = MAX_SIDE.toFloat() / max(decoded.width, decoded.height)
        if (scale < 1f) matrix.postScale(scale, scale)
        if (matrix.isIdentity) return decoded
        val result = Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true)
        if (result !== decoded) decoded.recycle()
        return result
    }

    /** Transformation qui remet l'image à l'endroit d'après l'étiquette EXIF (BitmapFactory ne l'applique pas). */
    private fun orientation(uri: Uri): Matrix {
        val code = try {
            appContext.contentResolver.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (e: IOException) {
            ExifInterface.ORIENTATION_NORMAL
        }
        return Matrix().apply {
            when (code) {
                ExifInterface.ORIENTATION_ROTATE_90 -> postRotate(90f)
                ExifInterface.ORIENTATION_ROTATE_180 -> postRotate(180f)
                ExifInterface.ORIENTATION_ROTATE_270 -> postRotate(270f)
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> postScale(-1f, 1f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> postScale(1f, -1f)
                ExifInterface.ORIENTATION_TRANSPOSE -> {
                    postRotate(90f)
                    postScale(-1f, 1f)
                }
                ExifInterface.ORIENTATION_TRANSVERSE -> {
                    postRotate(270f)
                    postScale(-1f, 1f)
                }
            }
        }
    }

    /** Niveaux de gris (77 R + 150 G + 29 B) / 256, ligne par ligne. */
    private fun toGray(bitmap: Bitmap): ByteArray {
        val width = bitmap.width
        val height = bitmap.height
        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
        val gray = ByteArray(pixels.size)
        for (i in pixels.indices) {
            val c = pixels[i]
            val luma = (((c shr 16) and 0xFF) * 77 + ((c shr 8) and 0xFF) * 150 + (c and 0xFF) * 29) shr 8
            gray[i] = luma.toByte()
        }
        return gray
    }

    /** Texte et confiance moyenne (0 à 100) ; la segmentation est automatique (plusieurs blocs possibles). */
    private fun recognize(gray: ByteArray, width: Int, height: Int): Pair<String, Int> {
        val dataRoot = ensureTessData()
        val api = TessBaseAPI()
        try {
            if (!api.init(dataRoot.absolutePath, LANGUAGES, TessBaseAPI.OEM_LSTM_ONLY)) {
                throw IOException("Tesseract : initialisation impossible")
            }
            api.setPageSegMode(TessBaseAPI.PageSegMode.PSM_AUTO)
            api.setImage(gray, width, height, 1, width)
            val text = api.getUTF8Text().orEmpty()
            return text to api.meanConfidence()
        } finally {
            api.recycle()
        }
    }

    /** Copie les données de langue depuis les assets (une fois) ; Tesseract veut un chemin de fichier. */
    private fun ensureTessData(): File {
        val root = appContext.filesDir
        val dir = File(root, "tessdata").apply { mkdirs() }
        for (name in DATA_FILES) {
            val target = File(dir, name)
            val size = try {
                appContext.assets.open("tessdata/$name").use { it.available().toLong() }
            } catch (e: FileNotFoundException) {
                throw IOException("données Tesseract absentes de l'APK ($name)", e)
            }
            if (size > 0 && target.length() == size) continue
            val partial = File(dir, "$name.part")
            appContext.assets.open("tessdata/$name").use { input -> partial.outputStream().use { input.copyTo(it) } }
            if (!partial.renameTo(target)) throw IOException("copie de $name impossible")
        }
        return root
    }

    /** Miniature en niveaux de gris de ce que voit l'OCR (un pixel sur `step`, sans lissage). */
    private fun preview(gray: ByteArray, width: Int, height: Int): Bitmap {
        val step = (max(width, height) + PREVIEW_SIDE - 1) / PREVIEW_SIDE
        val previewWidth = width / step
        val previewHeight = height / step
        val colors = IntArray(previewWidth * previewHeight)
        for (y in 0 until previewHeight) {
            val row = y * step * width
            for (x in 0 until previewWidth) {
                val v = gray[row + x * step].toInt() and 0xFF
                colors[y * previewWidth + x] = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
            }
        }
        return Bitmap.createBitmap(colors, previewWidth, previewHeight, Bitmap.Config.ARGB_8888)
    }

    private companion object {
        /** Plus grand côté de la photo remise à Gemma, qui la réduit encore à son budget de jetons. */
        const val MODEL_SIDE = 1024

        /** Plus grand côté de l'image lue : une page A4 y garde ≈ 250 dpi. */
        const val MAX_SIDE = 3000
        const val PREVIEW_SIDE = 720
        const val LANGUAGES = "fra+eng"
        val DATA_FILES = listOf("fra.traineddata", "eng.traineddata")
        val lock = Mutex()

        fun millis(from: Long, to: Long): Long = (to - from) / 1_000_000

        fun seconds(ms: Long): String = decimal("%.1f", ms / 1000.0)

        fun decimal(pattern: String, value: Double): String = String.format(Locale.FRANCE, pattern, value)
    }
}

package com.oell.engine

import org.json.JSONArray
import org.json.JSONObject

/** Schéma d'une liste de composants, calculé en Rust (`oell_core::circuit`) ; ici, le pont JNI et sa lecture. */
object CircuitDraw {
    init {
        System.loadLibrary("oell_core")
    }

    class Label(val x: Float, val y: Float, val text: String, val centered: Boolean)

    class Drawing(
        val width: Float,
        val height: Float,
        /** Chaque trait : x, y, x, y… */
        val lines: List<FloatArray>,
        val dots: List<Pair<Float, Float>>,
        val labels: List<Label>,
        val notes: List<String>,
        val svg: String,
    )

    @JvmStatic
    external fun nativeRender(text: String): String

    /** Lève une exception (message en français) si aucun composant n'est lisible. */
    fun render(text: String): Drawing {
        val o = JSONObject(nativeRender(text))
        fun <T> JSONArray.map(read: (JSONArray, Int) -> T) = List(length()) { read(this, it) }
        return Drawing(
            width = o.getDouble("width").toFloat(),
            height = o.getDouble("height").toFloat(),
            lines = o.getJSONArray("lines").map { a, i ->
                val line = a.getJSONArray(i)
                FloatArray(line.length()) { line.getDouble(it).toFloat() }
            },
            dots = o.getJSONArray("dots").map { a, i ->
                val dot = a.getJSONArray(i)
                dot.getDouble(0).toFloat() to dot.getDouble(1).toFloat()
            },
            labels = o.getJSONArray("texts").map { a, i ->
                val t = a.getJSONObject(i)
                Label(t.getDouble("x").toFloat(), t.getDouble("y").toFloat(), t.getString("t"), t.getBoolean("c"))
            },
            notes = o.getJSONArray("notes").map { a, i -> a.getString(i) },
            svg = o.getString("svg"),
        )
    }
}

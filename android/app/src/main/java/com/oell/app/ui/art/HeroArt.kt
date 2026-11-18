package com.oell.app.ui.art

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.unit.dp
import com.oell.app.ui.theme.OellColors
import kotlin.math.sqrt

/**
 * Paysage doré (ciel, montagnes, lac) et sphère de verre avec son anneau, dessinés au Canvas :
 * rien n'est une image bitmap, donc le rendu reste net sur n'importe quel écran (« 8K » compris) et ne pèse rien
 * en mémoire. C'est une interprétation vectorielle de la maquette ; pour la fidélité exacte de l'illustration,
 * fournir l'image sans interface et l'ajouter en drawable-nodpi.
 */
@Composable
fun HeroArt(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier.clipToBounds()) {
        val w = size.width
        val h = size.height
        val horizon = h * 0.80f
        drawSky(w, h, horizon)
        drawRidge(FAR_RIDGE, mirror = false, w, h, horizon, near = false)
        drawRidge(FAR_RIDGE_R, mirror = true, w, h, horizon, near = false)
        drawRidge(NEAR_RIDGE, mirror = false, w, h, horizon, near = true)
        drawRidge(NEAR_RIDGE_R, mirror = true, w, h, horizon, near = true)
        drawLake(w, h, horizon)
        drawOrbit(w, h, front = false)
        drawSphere(w, h)
        drawOrbit(w, h, front = true)
    }
}

// Crêtes : paires (x en fraction de la largeur, y en fraction de la hauteur), de l'extérieur vers le centre.
private val FAR_RIDGE = floatArrayOf(0f, 0.46f, 0.07f, 0.40f, 0.12f, 0.46f, 0.19f, 0.34f, 0.26f, 0.46f, 0.33f, 0.58f, 0.40f, 0.72f)
private val FAR_RIDGE_R = floatArrayOf(0f, 0.50f, 0.06f, 0.42f, 0.13f, 0.50f, 0.20f, 0.38f, 0.27f, 0.50f, 0.34f, 0.62f, 0.41f, 0.74f)
private val NEAR_RIDGE = floatArrayOf(0f, 0.55f, 0.05f, 0.47f, 0.09f, 0.53f, 0.14f, 0.42f, 0.19f, 0.54f, 0.25f, 0.64f, 0.31f, 0.73f, 0.37f, 0.80f)
private val NEAR_RIDGE_R = floatArrayOf(0f, 0.53f, 0.05f, 0.45f, 0.10f, 0.51f, 0.16f, 0.39f, 0.21f, 0.52f, 0.27f, 0.63f, 0.33f, 0.72f, 0.38f, 0.80f)

// Réseau de la sphère : nœuds dans le disque unité, arêtes par paires d'indices.
private val NODES = floatArrayOf(
    -0.55f, -0.45f, -0.20f, -0.70f, 0.25f, -0.62f, 0.60f, -0.30f, 0.70f, 0.15f, 0.40f, 0.55f,
    -0.05f, 0.72f, -0.50f, 0.50f, -0.72f, 0.05f, -0.30f, -0.10f, 0.30f, 0.20f,
)
private val EDGES = intArrayOf(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 0, 0, 9, 1, 9, 9, 10, 2, 10, 10, 4, 10, 5, 9, 7, 9, 8)

/** Sphère : 30 % de la largeur en rayon (60 % en diamètre), bornée par la hauteur du paysage. */
private fun sphereRadius(w: Float, h: Float): Float = minOf(w * 0.30f, h * 0.34f)

private fun sphereCenter(w: Float, h: Float): Offset = Offset(w / 2f, h * 0.45f)

private fun DrawScope.drawSky(w: Float, h: Float, horizon: Float) {
    drawRect(
        brush = Brush.verticalGradient(
            0f to Color.Transparent,
            0.45f to OellColors.Amber.copy(alpha = 0.22f),
            1f to OellColors.GoldLight.copy(alpha = 0.50f),
            startY = 0f,
            endY = horizon,
        ),
        size = Size(w, horizon),
    )
    val sun = sphereCenter(w, h)
    drawCircle(
        brush = Brush.radialGradient(
            0f to OellColors.GoldLight.copy(alpha = 0.55f),
            0.5f to OellColors.Gold.copy(alpha = 0.18f),
            1f to Color.Transparent,
            center = sun,
            radius = w * 0.75f,
        ),
        radius = w * 0.75f,
        center = sun,
    )
}

private fun DrawScope.drawRidge(points: FloatArray, mirror: Boolean, w: Float, h: Float, horizon: Float, near: Boolean) {
    fun px(i: Int): Float = (if (mirror) 1f - points[i] else points[i]) * w
    fun py(i: Int): Float = points[i + 1] * h
    val outline = Path()
    var i = 0
    while (i < points.size) {
        if (i == 0) outline.moveTo(px(i), py(i)) else outline.lineTo(px(i), py(i))
        i += 2
    }
    val last = points.size - 2
    val fillPath = Path()
    fillPath.addPath(outline)
    fillPath.lineTo(px(last), horizon)
    fillPath.lineTo(px(0), horizon)
    fillPath.close()
    val top = if (near) OellColors.Sepia.copy(alpha = 0.55f) else OellColors.Amber.copy(alpha = 0.30f)
    val bottom = if (near) OellColors.Ebony.copy(alpha = 0.95f) else OellColors.Sepia.copy(alpha = 0.25f)
    drawPath(
        path = fillPath,
        brush = Brush.verticalGradient(0f to top, 1f to bottom, startY = h * 0.30f, endY = horizon),
    )
    drawPath(
        path = outline,
        color = OellColors.GoldLight.copy(alpha = if (near) 0.40f else 0.20f),
        style = Stroke(width = 1.dp.toPx()),
    )
}

private fun DrawScope.drawLake(w: Float, h: Float, horizon: Float) {
    drawRect(
        brush = Brush.verticalGradient(
            0f to OellColors.Amber.copy(alpha = 0.45f),
            1f to OellColors.Ebony.copy(alpha = 0.90f),
            startY = horizon,
            endY = h,
        ),
        topLeft = Offset(0f, horizon),
        size = Size(w, h - horizon),
    )
    // Traînée du reflet de la sphère
    val streakW = w * 0.07f
    drawRect(
        brush = Brush.verticalGradient(
            0f to OellColors.GoldLight.copy(alpha = 0.55f),
            1f to Color.Transparent,
            startY = horizon,
            endY = h,
        ),
        topLeft = Offset(w / 2f - streakW / 2f, horizon),
        size = Size(streakW, h - horizon),
    )
    // Scintillements horizontaux de plus en plus étroits vers le bas
    for (k in 1..7) {
        val t = k / 8f
        val y = horizon + (h - horizon) * t
        val half = w * 0.22f * (1f - t)
        drawLine(
            color = OellColors.GoldLight.copy(alpha = 0.30f * (1f - t)),
            start = Offset(w / 2f - half, y),
            end = Offset(w / 2f + half, y),
            strokeWidth = 1.dp.toPx(),
            cap = StrokeCap.Round,
        )
    }
}

/** Anneau d'orbite : l'ellipse entière derrière la sphère, puis sa moitié basse devant (comme sur la maquette). */
private fun DrawScope.drawOrbit(w: Float, h: Float, front: Boolean) {
    val r = sphereRadius(w, h)
    val c = sphereCenter(w, h)
    val rx = r * 1.52f
    val ry = r * 0.40f
    val ring = Brush.horizontalGradient(
        0f to OellColors.Gold.copy(alpha = 0.20f),
        0.5f to OellColors.GoldLight.copy(alpha = if (front) 0.95f else 0.55f),
        1f to OellColors.Gold.copy(alpha = 0.20f),
        startX = c.x - rx,
        endX = c.x + rx,
    )
    rotate(degrees = -4f, pivot = c) {
        val topLeft = Offset(c.x - rx, c.y - ry)
        val size = Size(rx * 2f, ry * 2f)
        if (front) {
            drawArc(brush = ring, startAngle = 0f, sweepAngle = 180f, useCenter = false, topLeft = topLeft, size = size, style = Stroke(width = 1.8.dp.toPx(), cap = StrokeCap.Round))
        } else {
            drawOval(brush = ring, topLeft = topLeft, size = size, style = Stroke(width = 1.4.dp.toPx()))
            val inner = 0.94f
            drawOval(
                brush = ring,
                topLeft = Offset(c.x - rx * inner, c.y - ry * inner),
                size = Size(rx * 2f * inner, ry * 2f * inner),
                style = Stroke(width = 0.9.dp.toPx()),
            )
        }
    }
}

private fun DrawScope.drawSphere(w: Float, h: Float) {
    val r = sphereRadius(w, h)
    val c = sphereCenter(w, h)
    val hair = 0.8.dp.toPx()

    // Halo
    drawCircle(
        brush = Brush.radialGradient(
            0f to OellColors.GoldLight.copy(alpha = 0.45f),
            1f to Color.Transparent,
            center = c,
            radius = r * 2.1f,
        ),
        radius = r * 2.1f,
        center = c,
    )
    // Verre : ébène au bord, ambre sombre vers le centre
    drawCircle(
        brush = Brush.radialGradient(
            0f to Color(0xFF3A2C12),
            0.55f to Color(0xFF16110A),
            1f to OellColors.Ebony,
            center = c,
            radius = r,
        ),
        radius = r,
        center = c,
    )

    val disc = Path().apply { addOval(Rect(center = c, radius = r)) }
    clipPath(disc) {
        // Méridiens et parallèles
        for (k in floatArrayOf(0.2f, 0.5f, 0.8f)) {
            drawOval(
                color = OellColors.Gold.copy(alpha = 0.20f),
                topLeft = Offset(c.x - r * k, c.y - r),
                size = Size(2f * r * k, 2f * r),
                style = Stroke(width = hair),
            )
        }
        drawLine(OellColors.Gold.copy(alpha = 0.25f), Offset(c.x, c.y - r), Offset(c.x, c.y + r), hair)
        for (lat in floatArrayOf(-0.6f, -0.3f, 0.3f, 0.6f)) {
            val rr = r * sqrt(1f - lat * lat)
            drawOval(
                color = OellColors.Gold.copy(alpha = 0.20f),
                topLeft = Offset(c.x - rr, c.y + r * lat - rr * 0.12f),
                size = Size(2f * rr, rr * 0.24f),
                style = Stroke(width = hair),
            )
        }
        // Réseau lumineux
        var e = 0
        while (e < EDGES.size) {
            val a = EDGES[e] * 2
            val b = EDGES[e + 1] * 2
            drawLine(
                color = OellColors.GoldLight.copy(alpha = 0.28f),
                start = Offset(c.x + NODES[a] * r, c.y + NODES[a + 1] * r),
                end = Offset(c.x + NODES[b] * r, c.y + NODES[b + 1] * r),
                strokeWidth = hair,
            )
            e += 2
        }
        var n = 0
        while (n < NODES.size) {
            drawCircle(
                color = OellColors.GoldLight.copy(alpha = 0.85f),
                radius = 1.3.dp.toPx(),
                center = Offset(c.x + NODES[n] * r, c.y + NODES[n + 1] * r),
            )
            n += 2
        }
        // Noyau : anneaux concentriques, viseur, cœur lumineux
        for (f in floatArrayOf(0.20f, 0.30f, 0.40f)) {
            drawCircle(
                color = OellColors.GoldLight.copy(alpha = 0.50f - f * 0.5f),
                radius = r * f,
                center = c,
                style = Stroke(width = hair),
            )
        }
        drawLine(OellColors.GoldLight.copy(alpha = 0.45f), Offset(c.x - r * 0.44f, c.y), Offset(c.x + r * 0.44f, c.y), hair)
        drawLine(OellColors.GoldLight.copy(alpha = 0.45f), Offset(c.x, c.y - r * 0.44f), Offset(c.x, c.y + r * 0.44f), hair)
        drawCircle(
            brush = Brush.radialGradient(
                0f to Color(0xFFFFF6D8),
                0.35f to OellColors.GoldLight.copy(alpha = 0.85f),
                1f to Color.Transparent,
                center = c,
                radius = r * 0.20f,
            ),
            radius = r * 0.20f,
            center = c,
        )
    }

    // Bord du verre et reflet en bas à droite
    drawCircle(
        brush = Brush.linearGradient(
            0f to OellColors.GoldLight.copy(alpha = 0.90f),
            0.5f to Color.Transparent,
            1f to OellColors.Gold.copy(alpha = 0.70f),
            start = Offset(c.x - r, c.y - r),
            end = Offset(c.x + r, c.y + r),
        ),
        radius = r,
        center = c,
        style = Stroke(width = 1.5.dp.toPx()),
    )
    val inset = r * 0.94f
    drawArc(
        color = OellColors.GoldLight.copy(alpha = 0.45f),
        startAngle = 15f,
        sweepAngle = 55f,
        useCenter = false,
        topLeft = Offset(c.x - inset, c.y - inset),
        size = Size(inset * 2f, inset * 2f),
        style = Stroke(width = 2.dp.toPx(), cap = StrokeCap.Round),
    )
}

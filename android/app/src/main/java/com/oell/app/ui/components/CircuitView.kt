package com.oell.app.ui.components

import android.graphics.Paint
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.unit.dp
import com.oell.app.OellRuntime
import com.oell.app.ui.theme.OellType
import com.oell.engine.CircuitDraw

/** Le schéma d'un bloc « circuit », ses remarques, et son enregistrement en SVG. */
@Composable
internal fun CircuitView(block: String) {
    val result = remember(block) { runCatching { CircuitDraw.render(block) } }
    val drawing = result.getOrNull()
    if (drawing == null) {
        Text(text = "Schéma impossible : ${result.exceptionOrNull()?.message}", style = OellType.footer)
        return
    }
    Column {
        Spacer(Modifier.height(8.dp))
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(drawing.width / drawing.height)
                .background(Color.White, RoundedCornerShape(8.dp)),
        ) {
            val factor = size.width / drawing.width
            scale(factor, pivot = Offset.Zero) {
                for (line in drawing.lines) {
                    val path = Path()
                    path.moveTo(line[0], line[1])
                    for (i in 2 until line.size step 2) path.lineTo(line[i], line[i + 1])
                    drawPath(path, Color.Black, style = Stroke(width = 2f))
                }
                for ((x, y) in drawing.dots) drawCircle(Color.Black, radius = 4f, center = Offset(x, y))
                val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = 15f }
                drawIntoCanvas { canvas ->
                    for (label in drawing.labels) {
                        paint.textAlign = if (label.centered) Paint.Align.CENTER else Paint.Align.LEFT
                        canvas.nativeCanvas.drawText(label.text, label.x, label.y, paint)
                    }
                }
            }
        }
        for (note in drawing.notes) {
            Spacer(Modifier.height(4.dp))
            Text(text = "• $note", style = OellType.footer)
        }
        Spacer(Modifier.height(8.dp))
        GlassButton(text = "Enregistrer le schéma (SVG)", onClick = { OellRuntime.saveSchema(drawing.svg) })
    }
}

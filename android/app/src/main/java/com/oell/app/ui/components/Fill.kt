package com.oell.app.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/** Répartit les cartes sur toute la hauteur, avec au moins [spacing] entre elles (le contenu long défile). */
object FillHeight : Arrangement.Vertical {
    override val spacing: Dp = 12.dp

    override fun Density.arrange(totalSize: Int, sizes: IntArray, outPositions: IntArray) {
        val gaps = sizes.size - 1
        val gap = if (gaps > 0) maxOf(spacing.roundToPx(), (totalSize - sizes.sum()) / gaps) else 0
        var y = 0
        for (i in sizes.indices) {
            outPositions[i] = y
            y += sizes[i] + gap
        }
    }
}

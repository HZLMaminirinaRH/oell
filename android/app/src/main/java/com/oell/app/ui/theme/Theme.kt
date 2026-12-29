package com.oell.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.sp

/** Palette relevée sur l'icône (or, crème, sépia sur ébène) et sur la maquette d'accueil. */
object OellColors {
    val Ebony = Color(0xFF0B0B0C)
    val EbonySoft = Color(0xFF141416)
    val Gold = Color(0xFFD4AF37)
    val GoldLight = Color(0xFFF3E5AB)
    val GoldDeep = Color(0xFFC59B27)
    val Sepia = Color(0xFFA37033)
    val Amber = Color(0xFFB27A2E)
    val TextPrimary = Color(0xFFF7F2E6)
    val TextMuted = Color(0xFFB9B0A0)
    val TextSlogan = Color(0xFFD8D0BE)
}

/** Fond de tous les écrans : ébène, voile ambré vers l'horizon du paysage, ébène en bas. */
val OellBackground: Brush = Brush.verticalGradient(
    0f to OellColors.Ebony,
    0.30f to Color(0xFF15100A),
    0.55f to Color(0xFF241A0C),
    0.80f to Color(0xFF120E08),
    1f to OellColors.Ebony,
)

/**
 * Styles de texte. Tailles estimées d'après la maquette (calibrées sur l'horloge de la barre d'état à 14 sp,
 * soit ≈ 1,7 px/dp) : slogan 12 sp espacé, accroche 16 sp, titres de cartes 15 sp, sous-titres 11 sp,
 * bouton 20 sp.
 */
object OellType {
    private val sans = FontFamily.Default

    val slogan = TextStyle(
        fontFamily = sans, fontSize = 15.sp, lineHeight = 24.sp, fontWeight = FontWeight.Medium, color = OellColors.TextSlogan, letterSpacing = 1.5.sp,
    )
    val tagline = TextStyle(
        fontFamily = sans, fontSize = 17.sp, lineHeight = 26.sp, fontWeight = FontWeight.Medium, color = OellColors.TextPrimary,
    )
    val cardTitle = TextStyle(
        fontFamily = sans, fontSize = 18.sp, lineHeight = 24.sp, fontWeight = FontWeight.SemiBold, color = OellColors.TextPrimary,
    )
    val cardSubtitle = TextStyle(
        fontFamily = sans, fontSize = 15.sp, lineHeight = 20.sp, fontWeight = FontWeight.Medium, color = OellColors.TextMuted,
    )
    val button = TextStyle(
        fontFamily = sans, fontSize = 20.sp, lineHeight = 26.sp, fontWeight = FontWeight.Medium, color = OellColors.GoldLight, letterSpacing = 0.4.sp,
    )
    val pageTitle = TextStyle(
        fontFamily = sans, fontSize = 22.sp, lineHeight = 28.sp, fontWeight = FontWeight.SemiBold, color = OellColors.TextPrimary,
    )
    val pageSubtitle = TextStyle(
        fontFamily = sans, fontSize = 15.sp, lineHeight = 20.sp, fontWeight = FontWeight.Medium, color = OellColors.TextMuted,
    )
    val body = TextStyle(
        fontFamily = sans, fontSize = 16.sp, lineHeight = 24.sp, fontWeight = FontWeight.Normal, color = OellColors.TextPrimary,
    )
    val footer = TextStyle(
        fontFamily = sans, fontSize = 15.sp, lineHeight = 20.sp, fontWeight = FontWeight.Medium, color = OellColors.TextMuted,
    )

    /** « OELL » : capitales, italique, souligné. Android n'embarque pas Arial : SansSerif (Roboto) en tient lieu. */
    val oellMark = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontSize = 15.sp,
        fontWeight = FontWeight.Bold,
        fontStyle = FontStyle.Italic,
        textDecoration = TextDecoration.Underline,
        color = OellColors.Gold,
    )
}

@Composable
fun OellTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = darkColorScheme(
            primary = OellColors.Gold,
            onPrimary = OellColors.Ebony,
            background = OellColors.Ebony,
            onBackground = OellColors.TextPrimary,
            surface = OellColors.EbonySoft,
            onSurface = OellColors.TextPrimary,
        ),
        content = content,
    )
}

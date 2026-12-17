package com.oell.app.ui.screens

import android.content.Context
import android.content.SharedPreferences
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.isSpecified
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Zoom du texte de la conversation, au pincement à deux doigts. Couche additive : aucun style d'OellType, aucun dp/sp,
 * ni le thème, le verre ou les dégradés ne sont modifiés ; à 1,0 le rendu est exactement celui d'origine.
 *
 * Le facteur ne sert qu'à [zoomed] (tailles de texte des bulles). Il avance par paliers de 0,05 entre [MIN] et [MAX],
 * avec une zone d'accroche autour de 1,0, et il est conservé entre les lancements.
 */
internal class ChatZoomState(private val prefs: SharedPreferences) {
    private val applied = mutableFloatStateOf(snap(prefs.getFloat(KEY, 1f)))
    private var raw = applied.floatValue

    /** Facteur appliqué (1,0 = rendu d'origine). Lu en composition : un changement recompose les bulles. */
    val factor: Float get() = applied.floatValue

    /** Début d'un pincement : on repart du palier affiché. */
    fun begin() {
        raw = applied.floatValue
    }

    /** [change] : rapport d'écartement des doigts depuis l'événement précédent (supérieur à 1 : on agrandit). */
    fun pinchBy(change: Float) {
        raw = (raw * change).coerceIn(MIN, MAX)
        applied.floatValue = snap(raw)
    }

    /** Fin du geste : mémorise le palier atteint. */
    fun commit() {
        prefs.edit().putFloat(KEY, applied.floatValue).apply()
    }

    companion object {
        const val PREFS = "oell_chat_zoom"
        const val MIN = 0.85f
        const val MAX = 2.0f
        private const val KEY = "chat_zoom"
        private const val STEP = 0.05f
        private const val MAGNET = 0.07f

        /** Palier de 0,05 borné à [MIN]..[MAX] ; les paliers à moins de 0,07 de 1,0 retombent sur 1,0. */
        fun snap(value: Float): Float {
            val stepped = ((value / STEP).roundToInt() * STEP).coerceIn(MIN, MAX)
            return if (abs(stepped - 1f) <= MAGNET) 1f else stepped
        }
    }
}

@Composable
internal fun rememberChatZoom(): ChatZoomState {
    val appContext = LocalContext.current.applicationContext
    return remember(appContext) {
        ChatZoomState(appContext.getSharedPreferences(ChatZoomState.PREFS, Context.MODE_PRIVATE))
    }
}

/**
 * Pincement à deux doigts. Les événements sont observés avant les enfants (passe Initial), mais on ne consomme que
 * lorsque deux doigts au moins sont posés : le défilement et la sélection de texte à un doigt restent intacts.
 */
internal fun Modifier.chatPinchZoom(zoom: ChatZoomState): Modifier = pointerInput(zoom) {
    awaitEachGesture {
        awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Initial)
        var pinching = false
        do {
            val event = awaitPointerEvent(PointerEventPass.Initial)
            if (event.changes.count { it.pressed } >= 2) {
                if (!pinching) {
                    pinching = true
                    zoom.begin()
                }
                val change = event.calculateZoom()
                if (change != 1f) zoom.pinchBy(change)
                event.changes.forEach { if (it.positionChanged()) it.consume() }
            }
        } while (event.changes.any { it.pressed })
        if (pinching) zoom.commit()
    }
}

/** Texte agrandi ou réduit. À 1,0, le style d'origine est rendu tel quel (même instance). */
internal fun TextStyle.zoomed(factor: Float): TextStyle =
    if (factor == 1f) {
        this
    } else {
        copy(
            fontSize = fontSize.scaledBy(factor),
            lineHeight = lineHeight.scaledBy(factor),
            letterSpacing = letterSpacing.scaledBy(factor),
        )
    }

private fun TextUnit.scaledBy(factor: Float): TextUnit = if (isSpecified) this * factor else this

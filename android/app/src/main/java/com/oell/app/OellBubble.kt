package com.oell.app

import android.content.Context
import android.content.Intent
import android.graphics.PixelFormat
import android.provider.Settings
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.widget.ImageView
import kotlin.math.abs

/**
 * L'icône d'OELL posée par-dessus les autres applications. On la fait glisser ; un toucher ouvre OELL, un appui long
 * arrête la réponse et la voix.
 */
internal class OellBubble(private val context: Context) {
    private var view: View? = null

    fun show() {
        if (view != null || !Settings.canDrawOverlays(context)) return
        val density = context.resources.displayMetrics.density
        val size = (SIZE_DP * density).toInt()
        val place = WindowManager.LayoutParams(
            size,
            size,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = 0
            y = context.resources.displayMetrics.heightPixels / 3
        }
        val icon = ImageView(context).apply {
            setImageResource(R.mipmap.ic_launcher_round)
            contentDescription = "OELL : toucher pour ouvrir, appui long pour arrêter"
        }
        icon.setOnTouchListener(Drag(place))
        icon.setOnClickListener {
            context.startActivity(
                Intent(context, MainActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP),
            )
        }
        icon.setOnLongClickListener {
            OellRuntime.stop()
            true
        }
        // Refusé si l'autorisation vient d'être retirée : la notification reste là.
        runCatching { windows().addView(icon, place) }.onSuccess { view = icon }
    }

    fun hide() {
        view?.let { runCatching { windows().removeView(it) } }
        view = null
    }

    private fun windows() = context.getSystemService(WindowManager::class.java)

    private inner class Drag(private val place: WindowManager.LayoutParams) : View.OnTouchListener {
        private var startX = 0f
        private var startY = 0f
        private var fromX = 0
        private var fromY = 0
        private var moving = false

        override fun onTouch(v: View, event: MotionEvent): Boolean {
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    startX = event.rawX
                    startY = event.rawY
                    fromX = place.x
                    fromY = place.y
                    moving = false
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = event.rawX - startX
                    val dy = event.rawY - startY
                    val slop = ViewConfiguration.get(context).scaledTouchSlop
                    if (moving || abs(dx) > slop || abs(dy) > slop) {
                        if (!moving) v.cancelLongPress()
                        moving = true
                        place.x = fromX + dx.toInt()
                        place.y = fromY + dy.toInt()
                        runCatching { windows().updateViewLayout(v, place) }
                    }
                }
            }
            // Vrai pendant un glissement : ni clic ni appui long ensuite.
            if (moving && event.actionMasked == MotionEvent.ACTION_UP) v.isPressed = false
            return moving
        }
    }

    private companion object {
        const val SIZE_DP = 56
    }
}

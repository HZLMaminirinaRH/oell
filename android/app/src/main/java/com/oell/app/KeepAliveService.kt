package com.oell.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager

/**
 * Service au premier plan, le temps d'une réponse et de sa lecture : Android laisse alors OELL générer et parler
 * pendant que l'on travaille ailleurs. La notification permet d'ouvrir l'application ou de tout arrêter.
 */
class KeepAliveService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null
    private val bubble by lazy { OellBubble(this) }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        instance = this
        // Toujours en premier : Android l'exige après chaque démarrage, même si le travail est déjà fini.
        show()
        if (wakeLock == null) {
            wakeLock = getSystemService(PowerManager::class.java)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "oell:generation")
                .apply {
                    setReferenceCounted(false)
                    acquire(MAX_AWAKE_MS)
                }
        }
        if (intent?.action == ACTION_STOP) OellRuntime.stop()
        if (intent?.action == ACTION_STOP || !wanted) close() else refreshBubble()
        return START_NOT_STICKY
    }

    /** La bulle n'est là que si elle est demandée et qu'OELL n'est pas à l'écran. */
    private fun refreshBubble() {
        if (bubbleWanted && !appVisible) bubble.show() else bubble.hide()
    }

    override fun onDestroy() {
        bubble.hide()
        wakeLock?.takeIf { it.isHeld }?.release()
        wakeLock = null
        if (instance === this) instance = null
        super.onDestroy()
    }

    private fun close() {
        bubble.hide()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun show() {
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL, "Réponse en cours", NotificationManager.IMPORTANCE_LOW),
        )
        val open = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val stop = PendingIntent.getService(
            this,
            1,
            Intent(this, KeepAliveService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val notification = Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.stat_notify_chat)
            .setContentTitle("OELL travaille")
            .setContentText("Réponse ou lecture en cours.")
            .setContentIntent(open)
            .setOngoing(true)
            .addAction(Notification.Action.Builder(null, "Ouvrir", open).build())
            .addAction(Notification.Action.Builder(null, "Arrêter", stop).build())
            .build()
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIFICATION, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTIFICATION, notification)
        }
    }

    companion object {
        private const val CHANNEL = "answer"
        private const val NOTIFICATION = 1
        private const val ACTION_STOP = "com.oell.app.STOP"
        private const val MAX_AWAKE_MS = 30 * 60 * 1000L

        private var wanted = false
        private var instance: KeepAliveService? = null
        private var bubbleWanted = false
        private var appVisible = true

        fun setBubble(wantedByUser: Boolean) {
            bubbleWanted = wantedByUser
            instance?.refreshBubble()
        }

        fun setAppVisible(visible: Boolean) {
            appVisible = visible
            if (wanted) instance?.refreshBubble()
        }

        /** À appeler depuis le fil principal, application visible. */
        fun start(context: Context) {
            wanted = true
            // Refusé par Android si l'application n'est plus visible : la génération continue sans le service.
            runCatching { context.startForegroundService(Intent(context, KeepAliveService::class.java)) }
        }

        fun stop() {
            wanted = false
            instance?.close()
        }
    }
}

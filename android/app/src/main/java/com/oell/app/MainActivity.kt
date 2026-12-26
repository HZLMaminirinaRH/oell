package com.oell.app

import android.Manifest
import android.content.ComponentCallbacks2
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.enableEdgeToEdge
import com.oell.app.ui.OellApp

class MainActivity : ComponentActivity() {
    private val askNotifications = registerForActivityResult(ActivityResultContracts.RequestPermission()) {}

    override fun onCreate(savedInstanceState: Bundle?) {
        // Fond sombre : barres système transparentes, icônes claires.
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        OellRuntime.init(applicationContext)
        // Android 13 et plus : sans cet accord, la notification « Ouvrir / Arrêter » reste cachée.
        if (savedInstanceState == null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            askNotifications.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        setContent { OellApp() }
    }

    override fun onStart() {
        super.onStart()
        KeepAliveService.setAppVisible(true)
        ExitReport.note(this, visible = true)
    }

    override fun onStop() {
        super.onStop()
        KeepAliveService.setAppVisible(false)
        ExitReport.note(this, visible = false)
    }

    // L'application passe en arrière-plan ou le système manque de mémoire : le projecteur de vision est libéré
    // (il se recharge tout seul au prochain tour avec image).
    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) OellRuntime.onTrimMemory()
    }
}

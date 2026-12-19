package com.oell.app.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import com.oell.app.ui.screens.ChatScreen
import com.oell.app.ui.screens.CopyrightScreen
import com.oell.app.ui.screens.HomeScreen
import com.oell.app.ui.screens.ModelsScreen
import com.oell.app.ui.screens.PlaceholderScreen
import com.oell.app.ui.screens.VisionScreen
import com.oell.app.ui.theme.OellBackground
import com.oell.app.ui.theme.OellTheme

/** Identifiants des écrans (navigation minimale, sans dépendance supplémentaire). */
object Routes {
    const val HOME = "home"
    const val COPYRIGHT = "copyright"
    const val CHAT = "chat"
    const val VISION = "vision"
    const val MEMORY = "memory"
    const val MODELS = "models"
}

@Composable
fun OellApp() {
    var route by rememberSaveable { mutableStateOf(Routes.HOME) }
    BackHandler(enabled = route != Routes.HOME) { route = Routes.HOME }

    OellTheme {
        Box(Modifier.fillMaxSize().background(OellBackground)) {
            val back = { route = Routes.HOME }
            when (route) {
                Routes.HOME -> HomeScreen(onNavigate = { route = it })
                Routes.COPYRIGHT -> CopyrightScreen(onBack = back)
                Routes.CHAT -> ChatScreen(onBack = back, onOpenModels = { route = Routes.MODELS })
                Routes.VISION -> VisionScreen(
                    onBack = back,
                    onOpenChat = { route = Routes.CHAT },
                    onOpenModels = { route = Routes.MODELS },
                )
                Routes.MEMORY -> PlaceholderScreen("Mémoire", "Vos connaissances. Toujours avec vous.", back)
                Routes.MODELS -> ModelsScreen(onBack = back)
                else -> HomeScreen(onNavigate = { route = it })
            }
        }
    }
}

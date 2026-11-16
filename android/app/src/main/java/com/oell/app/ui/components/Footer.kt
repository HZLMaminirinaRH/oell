package com.oell.app.ui.components

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.widget.Toast
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.oell.app.ui.theme.OellColors
import com.oell.app.ui.theme.OellType
import java.time.LocalDate

object OellInfo {
    const val CONTACT_EMAIL = "hzlmaminirinarh@duck.com"
}

/** Version réellement installée (versionName du paquet) : elle change toute seule à chaque nouvelle version. */
fun appVersionName(context: Context): String = try {
    val pm = context.packageManager
    val info = if (Build.VERSION.SDK_INT >= 33) {
        pm.getPackageInfo(context.packageName, PackageManager.PackageInfoFlags.of(0))
    } else {
        @Suppress("DEPRECATION")
        pm.getPackageInfo(context.packageName, 0)
    }
    info.versionName ?: "?"
} catch (e: Exception) {
    "?"
}

fun copyToClipboard(context: Context, text: String) {
    val clipboard = context.getSystemService(ClipboardManager::class.java)
    clipboard?.setPrimaryClip(ClipData.newPlainText("OELL", text))
    // Android 13+ affiche lui-même une confirmation ; avant, on la montre nous-mêmes.
    if (Build.VERSION.SDK_INT < 33) {
        Toast.makeText(context, "Adresse copiée", Toast.LENGTH_SHORT).show()
    }
}

/** « Copyright © 2026 OELL v0.1.0 » : « Copyright © » mène à la page du copyright, « OELL » ouvre la boîte de contact. */
@Composable
fun CopyrightFooter(onCopyright: () -> Unit, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val year = remember { LocalDate.now().year }          // change automatiquement chaque année
    val version = remember { appVersionName(context) }
    var showContact by remember { mutableStateOf(false) }

    Row(modifier = modifier, verticalAlignment = Alignment.CenterVertically) {
        Text(
            text = "Copyright ©",
            style = OellType.footer,
            modifier = Modifier
                .clickable(role = Role.Button, onClick = onCopyright)
                .padding(vertical = 10.dp),
        )
        Text(text = " $year ", style = OellType.footer)
        Text(
            text = "OELL",
            style = OellType.oellMark,
            modifier = Modifier
                .clickable(role = Role.Button) { showContact = true }
                .padding(vertical = 10.dp),
        )
        Text(text = " v$version", style = OellType.footer)
    }

    if (showContact) ContactDialog(onDismiss = { showContact = false })
}

@Composable
fun ContactDialog(onDismiss: () -> Unit) {
    val context = LocalContext.current
    var copied by remember { mutableStateOf(false) }
    val shape = RoundedCornerShape(20.dp)
    AlertDialog(
        onDismissRequest = onDismiss,
        modifier = Modifier.border(width = 1.dp, brush = GlassBrushes.border, shape = shape),
        shape = shape,
        containerColor = OellColors.EbonySoft,
        title = { Text(text = "OELL", style = OellType.oellMark.copy(fontSize = 18.sp)) },
        text = {
            Text(
                text = "👉 ${OellInfo.CONTACT_EMAIL} 👈",
                style = OellType.body,
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth(),
            )
        },
        confirmButton = {
            TextButton(onClick = {
                copyToClipboard(context, OellInfo.CONTACT_EMAIL)
                copied = true
            }) {
                Text(text = if (copied) "COPIÉ ✓" else "COPIER", color = OellColors.Gold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text(text = "Fermer", color = OellColors.TextMuted) }
        },
    )
}

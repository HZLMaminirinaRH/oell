package com.oell.app.ui.screens

import androidx.compose.foundation.layout.heightIn
import androidx.compose.ui.unit.dp
import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import com.google.mlkit.vision.documentscanner.GmsDocumentScannerOptions
import com.google.mlkit.vision.documentscanner.GmsDocumentScanning
import com.google.mlkit.vision.documentscanner.GmsDocumentScanningResult
import com.oell.app.OellRuntime
import com.oell.app.ui.components.GlassButton

private tailrec fun Context.activity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.activity()
    else -> null
}

/**
 * Scanner de documents de Google (services Google Play) : il trouve la feuille, la capture seul et la redresse, sur
 * le téléphone. Il a son propre écran et sa propre autorisation d'appareil photo ; OELL ne reçoit que l'image.
 */
@Composable
internal fun DocumentScanButton(enabled: Boolean, onImage: (Uri) -> Unit, onProblem: (String) -> Unit) {
    val context = LocalContext.current
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.StartIntentSenderForResult()) { result ->
        OellRuntime.restoreAfterCamera()
        if (result.resultCode == Activity.RESULT_OK) {
            val page = GmsDocumentScanningResult.fromActivityResultIntent(result.data)?.pages?.firstOrNull()
            if (page != null) onImage(page.imageUri) else onProblem("Le scanner n'a rendu aucune page.")
        }
    }
    val unavailable = "Scanner indisponible : il demande les services Google Play, et une connexion au premier usage."
    GlassButton(
        text = "Scanner une feuille (cadrage automatique)",
        onClick = {
            val activity = context.activity()
            if (activity == null) {
                onProblem(unavailable)
            } else {
                val options = GmsDocumentScannerOptions.Builder()
                    .setGalleryImportAllowed(true)
                    .setPageLimit(1)
                    .setResultFormats(GmsDocumentScannerOptions.RESULT_FORMAT_JPEG)
                    .setScannerMode(GmsDocumentScannerOptions.SCANNER_MODE_FULL)
                    .build()
                OellRuntime.freeMemoryForCamera()
                GmsDocumentScanning.getClient(options).getStartScanIntent(activity)
                    .addOnSuccessListener { sender -> launcher.launch(IntentSenderRequest.Builder(sender).build()) }
                    .addOnFailureListener {
                        OellRuntime.restoreAfterCamera()
                        onProblem(unavailable)
                    }
            }
        },
        modifier = Modifier.fillMaxWidth().heightIn(min = 72.dp),
        enabled = enabled,
    )
}

package com.omnivoice.agent

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView

/**
 * Launcher screen for the on-device accessibility bridge.
 *
 * The service runs independently once enabled; this Activity only points the
 * user at Settings > Accessibility and states where the loopback bridge
 * listens. No layout XML or AndroidX dependency is required.
 */
class MainActivity : Activity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(64, 96, 64, 64)
        }

        val status = TextView(this).apply {
            text = "Bridge listening on 127.0.0.1:8765"
            textSize = 18f
        }

        val openSettings = Button(this).apply {
            text = "Open Accessibility Settings"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            }
        }

        root.addView(status)
        root.addView(openSettings)
        setContentView(root)
    }
}
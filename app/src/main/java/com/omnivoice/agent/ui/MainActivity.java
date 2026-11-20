package com.omnivoice.agent.ui;

import android.Manifest;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.EdgeToEdge;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import com.omnivoice.agent.OmniVoiceApplication;
import com.omnivoice.agent.R;
import com.omnivoice.agent.speech.VoicePipelineService;

/**
 * MainActivity: the app's launch screen.
 * <p>
 * In this scaffold this is a thin UI shell. Production will add:
 * - a "Start Listening" button that triggers VoiceCapture + pipeline service
 * - a settings panel for voice macros and Local Privacy Vault
 * - a log buffer showing pipeline events
 * </p>
 */
public class MainActivity extends AppCompatActivity {

    private TextView mStatus;
    private Button mStart;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        setContentView(R.layout.activity_main);

        mStatus = findViewById(R.id.status);
        mStart = findViewById(R.id.start_btn);
        mStart.setText("Start OmniVoice");

        // Request RECORD_AUDIO at runtime (needed for the pipeline).
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this,
                    new String[]{Manifest.permission.RECORD_AUDIO}, 100);
        }

        mStart.setOnClickListener(v -> {
            // Production: start VoicePipelineService as a foreground service,
            // after user explicitly enables Accessibility Service in Settings.
            Toast.makeText(this, "Tap Settings to enable Accessibility Service first",
                    Toast.LENGTH_LONG).show();
        });
    }
}

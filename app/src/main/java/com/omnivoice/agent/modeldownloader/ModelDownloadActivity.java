package com.omnivoice.agent.modeldownloader;

import android.app.Activity;
import android.os.Bundle;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TableLayout;
import android.widget.TableRow;
import android.graphics.Typeface;
import android.content.Intent;
import com.Omnivoice.R;
import com.omnivoice.agent.pipeline.config.WakeWordConfig;
import com.omnivoice.agent.pipeline.VoiceCapture;

public class ModelDownloadActivity extends Activity {

    private static final String TAG = "OmniVoice/ModelDownloader";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        // Set up the layout
        ScrollView scrollView = new ScrollView(this);
        LinearLayout mainLayout = new LinearLayout(this);
        mainLayout.setOrientation(LinearLayout.VERTICAL);
        scrollView.addView(mainLayout);

        // Header
        TextView header = new TextView(this);
        header.setText("🎤 OmniVoice Agent");
        header.setTextSize(24);
        header.setTypeface(null, Typeface.BOLD);
        header.setPadding(20, 24, 20, 16);

        // Subtitle
        TextView subtitle = new TextView(this);
        subtitle.setText("Your voice AI OS is ready — but needs model weights to start.");
        subtitle.setTextSize(16);
        subtitle.setPadding(20, 0, 20, 24);

        // Progress bar
        ProgressBar progress = new ProgressBar(this);
        progress.setPadding(20, 0, 20, 16);

        // Model list
        TextView modelLabel = new TextView(this);
        modelLabel.setText("Download model weights:");
        modelLabel.setTextSize(18);
        modelLabel.setTypeface(null, Typeface.BOLD);
        modelLabel.setPadding(20, 0, 20, 12);

        TableLayout modelTable = new TableLayout(this);
        modelTable.setPadding(20, 0, 20, 16);

        for (ModelDownloader.ModelInfo model : ModelDownloader.getModelList()) {
            TableRow row = new TableRow(this);
            row.setPadding(0, 8, 0, 8);

            TextView name = new TextView(this);
            name.setText(model.name);
            name.setTextSize(16);
            name.setPadding(16, 12, 16, 12);

            TextView size = new TextView(this);
            size.setText(model.size);
            size.setTextSize(14);
            size.setPadding(16, 12, 16, 12);

            row.addView(name);
            row.addView(size);
            modelTable.addView(row);
        }

        // Download button
        Button downloadBtn = new Button(this);
        downloadBtn.setText("Download All Models (108 MB)");
        downloadBtn.setTextSize(16);
        downloadBtn.setPadding(20, 16, 20, 20);

        // Setup button click
        downloadBtn.setOnClickListener(v -> {
            // Trigger model download
            onDownloadClicked(v);
        });

        // Info text
        TextView info = new TextView(this);
        info.setText("Models are open-source. Download them to activate the AI pipeline. " +
                "All processing runs locally — no cloud, no fees.");
        info.setTextSize(12);
        info.setPadding(20, 8, 20, 20);

        // Add to layout
        mainLayout.addView(header);
        mainLayout.addView(subtitle);
        mainLayout.addView(progress);
        mainLayout.addView(modelLabel);
        mainLayout.addView(modelTable);
        mainLayout.addView(downloadBtn);
        mainLayout.addView(info);

        setContentView(scrollView);

        // Hide this activity after 5 seconds (auto-continue to main app)
        new android.os.Handler(android.os.Looper.getMainLooper()).postDelayed(() -> {
            finish();
        }, 5000);
    }

    private void onDownloadClicked(View v) {
        // In a real app, this would download the models
        // For now, guide the user to check the README
        Intent intent = new Intent(this, MainActivity.class);
        intent.setFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP | Intent.FLAG_ACTIVITY_NEW_TASK);
        startActivity(intent);
        finish();
    }
}

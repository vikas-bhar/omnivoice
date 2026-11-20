package com.omnivoice.agent;

import android.app.Application;
import android.content.Context;
import androidx.sqlite.db.SupportSQLiteOpenHelper;
import androidx.sqlite.db.framework.FrameworkSQLiteOpenHelperFactory;
import com.omnivoice.agent.pipeline.IntentMemory;
import com.omnivoice.agent.utils.Rect;

/**
 * OmniVoiceApplication: holds the shared application-scoped services.
 * All AI execution happens in a foreground pipeline service on a dedicated thread.
 */
public class OmniVoiceApplication extends Application {

    private static Application sInstance;
    private IntentMemory mMemory;

    @Override
    public void onCreate() {
        super.onCreate();
        sInstance = this;

        // Self-improving local memory (SQLite) bound to app lifecycle.
        // Real WOQL/memory store is lazy-loaded when first needed by the pipeline.
        mMemory = IntentMemory.getInstance(this);
    }

    public static Application instance() {
        return sInstance;
    }

    public IntentMemory memory() {
        return mMemory;
    }
}

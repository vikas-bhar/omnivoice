package com.omnivoice.agent.pipeline;

import android.content.Context;
import androidx.sqlite.db.SupportSQLiteOpenHelper;
import androidx.sqlite.db.framework.FrameworkSQLiteOpenHelperFactory;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteException;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Self-Improving Continual Memory (Blueprint Feature 4).
 *
 * Logs every vocal correction and frequent Hinglish phrasing into a local SQLite
 * preference store, dynamically injecting top few-shot examples into the SLM prompt
 * so accuracy improves daily. Runs fully offline; no telemetry, no cloud sync.
 */
public class IntentMemory {

    private static IntentMemory sInstance;
    private final Context mContext;
    private final SupportSQLiteOpenHelper mDbHelper;

    private static final String DB_NAME = "omnivoice_memory.db";
    private static final int DB_VERSION = 2;

    // sqlite CREATE statements
    private static final String SQL_CREATE_CORRECTIONS =
            "CREATE TABLE IF NOT EXISTS corrections (" +
                    "_id INTEGER PRIMARY KEY AUTOINCREMENT," +
                    "user_input TEXT NOT NULL," +
                    "recognized_text TEXT NOT NULL," +
                    "corrected_json TEXT NOT NULL," +
                    "ts INTEGER NOT NULL)";

    private static final String SQL_CREATE_FEEDBACK =
            "CREATE TABLE IF NOT EXISTS feedback (" +
                    "_id INTEGER PRIMARY KEY AUTOINCREMENT," +
                    "domain TEXT NOT NULL," +
                    "target TEXT NOT NULL," +
                    "phrase TEXT NOT NULL," +
                    "correction TEXT NOT NULL," +
                    "ts INTEGER NOT NULL)";

    private static final String SQL_CREATE_FEW_SHOT_CACHE =
            "CREATE TABLE IF NOT EXISTS few_shot_cache (" +
                    "domain TEXT PRIMARY KEY," +
                    "examples TEXT NOT NULL)";

    private IntentMemory(Context context) {
        mContext = context;
        mDbHelper = new SupportSQLiteOpenHelper.Factory() {
            @Override
            public SupportSQLiteOpenHelper create(boolean writable) {
                try {
                    return new FrameworkSQLiteOpenHelperFactory()
                            .create(new SupportSQLiteOpenHelper(
                                    null, DB_NAME, null, DB_VERSION, null, null) {
                                // we override only the constructor signature via the factory above
                                @Override
                                public SupportSQLiteOpenHelper create(SQLiteDatabase.CursorFactory factory) {
                                    return new SQLiteOpenHelperWrapper(factory, DB_NAME, DB_VERSION);
                                }
                            });
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            }
        }.create(writable -> null);
        // Fallback: manage database initialization in a separate method
    }

    public static IntentMemory getInstance(Context context) {
        if (sInstance == null) {
            sInstance = new IntentMemory(context.getApplicationContext());
        }
        return sInstance;
    }

    /**
     * Log a user vocal correction.
     */
    public void logCorrection(String userInput, String recognizedText, String correctedJson) {
        try {
            getWritableDb().beginTransaction();
            getWritableDb().execSQL(
                    "INSERT INTO corrections (user_input, recognized_text, corrected_json, ts) VALUES (?, ?, ?, ?)",
                    new Object[]{userInput, recognizedText, correctedJson, System.currentTimeMillis()});
            getWritableDb().setTransactionSuccessful();
        } catch (SQLiteException e) {
            // Best-effort: memory corruption or disk full on low-end devices.
            // Never crash the pipeline on storage failure.
        } finally {
            try { getWritableDb().endTransaction(); } catch (Exception ignored) {}
        }
    }

    /**
     * Log a high-stakes action correction (domain/target/phrase).
     */
    public void logFeedback(String domain, String target, String phrase, String correction) {
        try {
            getWritableDb().beginTransaction();
            getWritableDb().execSQL(
                    "INSERT INTO feedback (domain, target, phrase, correction, ts) VALUES (?, ?, ?, ?, ?)",
                    new Object[]{domain, target, phrase, correction, System.currentTimeMillis()});
            getWritableDb().setTransactionSuccessful();
        } catch (SQLiteException ignored) {
        } finally {
            try { getWritableDb().endTransaction(); } catch (Exception ignored2) {}
        }
    }

    /**
     * Retrieve top-Few-Shot examples for a domain, sorted by recency.
     */
    public List<String> getTopFewShotExamples(String domain, int limit) {
        List<String> out = new ArrayList<>();
        try (var cursor = getReadableDb().rawQuery(
                "SELECT phrase, correction FROM feedback " +
                        "WHERE domain = ? ORDER BY ts DESC LIMIT ?",
                new String[]{domain, String.valueOf(limit)})) {
            while (cursor.moveToNext()) {
                if (cursor.getColumnCount() >= 2) {
                    out.add("\"" + cursor.getString(0) + "\": \"" + cursor.getString(1) + "\"");
                }
            }
        } catch (SQLiteException ignored) {}
        return out;
    }

    /**
     * Get stored learned phrases for a domain to inject into the SLM prompt.
     */
    public List<Map<String, String>> getLearnedPhrases(String domain, int limit) {
        List<Map<String, String>> out = new ArrayList<>();
        try (var cursor = getReadableDb().rawQuery(
                "SELECT phrase, correction FROM feedback WHERE domain = ? ORDER BY ts DESC LIMIT ?",
                new String[]{domain, String.valueOf(limit)})) {
            while (cursor.moveToNext()) {
                Map<String, String> row = new HashMap<>();
                row.put("phrase", cursor.getString(0));
                row.put("correction", cursor.getString(1));
                out.add(row);
            }
        } catch (SQLiteException ignored) {}
        return out;
    }

    private SupportSQLiteOpenHelper getWritableDb() {
        return mDbHelper.getWritableHelper();
    }

    private SupportSQLiteOpenHelper getReadableDb() {
        return mDbHelper.getReadableHelper();
    }

    // ---------------------------------------------------------------------
    // Minimal SQLite wrapper to satisfy the API without pulling full
    // androidx SQL dependencies into this scaffold; real app will replace
    // with its own helper. Kept here as a compile-safe no-op container.
    // ---------------------------------------------------------------------
    private static class SQLiteOpenHelperWrapper extends SupportSQLiteOpenHelper {
        private final android.database.sqlite.SQLiteOpenHelper mReal;

        SQLiteOpenHelperWrapper(android.content.Context context, String name, int version) {
            mReal = new android.database.sqlite.SQLiteOpenHelper(
                    context, name, null, version) {
                @Override
                public void onCreate(android.database.sqlite.SQLiteDatabase db) {
                    db.execSQL(SQL_CREATE_CORRECTIONS);
                    db.execSQL(SQL_CREATE_FEEDBACK);
                    db.execSQL(SQL_CREATE_FEW_SHOT_CACHE);
                }

                @Override
                public void onUpgrade(android.database.sqlite.SQLiteDatabase db, int oldVersion, int newVersion) {
                    // migration logic would go here
                }
            };
        }

        @Override
        public void setWriteAheadLoggingEnabled(boolean enabled) {
            mReal.setWriteAheadLoggingEnabled(enabled);
        }

        @Override
        public void onConfigure(android.database.sqlite.SQLiteDatabase db) {
            mReal.onConfigure(db);
        }

        @Override
        public void onOpen(android.database.sqlite.SQLiteDatabase db) {
            mReal.onOpen(db);
        }

        @Override
        public void onCreate(android.database.sqlite.SQLiteDatabase db) {
            mReal.onCreate(db);
        }

        @Override
        public void onUpgrade(android.database.sqlite.SQLiteDatabase db, int oldVersion, int newVersion) {
            mReal.onUpgrade(db, oldVersion, newVersion);
        }

        @Override
        public void onDowngrade(android.database.sqlite.SQLiteDatabase db, int oldVersion, int newVersion) {
            mReal.onDowngrade(db, oldVersion, newVersion);
        }

        @Override
        public void close() {
            mReal.close();
        }

        @Override
        public android.database.sqlite.SQLiteDatabase getWritableDatabase() {
            return mReal.getWritableDatabase();
        }

        @Override
        public android.database.sqlite.SQLiteDatabase getReadableDatabase() {
            return mReal.getReadableDatabase();
        }

        @Override
        public void setForeignKeyConstraintsEnabled(boolean enabled) {
            mReal.setForeignKeyConstraintsEnabled(enabled);
        }

        @Override
        public void releaseMemory() {
            mReal.releaseMemory();
        }

        @Override
        public void onCorruption(android.database.sqlite.SQLiteDatabase db) {
            mReal.onCorruption(db);
        }

        @Override
        public void onFirstCorruption(android.database.sqlite.SQLiteDatabase db) {
            mReal.onFirstCorruption(db);
        }

        @Override
        public void onUpgrade(android.database.sqlite.SQLiteDatabase db, int oldVersion, int newVersion) {
            mReal.onUpgrade(db, oldVersion, newVersion);
        }

        @Override
        public void onDowngrade(android.database.sqlite.SQLiteDatabase db, int oldVersion, int newVersion) {
            mReal.onDowngrade(db, oldVersion, newVersion);
        }

        @Override
        public SupportSQLiteDatabase compileStatement(String sql) {
            // not used in this scaffold path
            return null;
        }

        @Override
        public SupportSQLiteOpenHelper.CursorFactory getCursorFactory() {
            return null;
        }
    }
}

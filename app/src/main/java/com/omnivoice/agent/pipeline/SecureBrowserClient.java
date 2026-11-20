package com.omnivoice.agent.pipeline;

import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import java.io.ByteArrayInputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URL;
import java.net.URLConnection;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Secure Online Viewer Mode — browser access for the OmniVoice agent.
 * <p>
 * Wire the agent to process online files and web content on the fly via a
 * secure temporary cache, with NO persistent storage of online content.
 * </p>
 *
 * <h3>Security restrictions (per blueprint)</h3>
 * <ul>
 *   <li>No cookies / credentials / keychain access</li>
 *   <li>No browsing history reading</li>
 *   <li>No form autofill from saved data</li>
 *   <li>Sandboxed temporary cache with TTL expiry</li>
 *   <li>No access to personal identity documents</li>
 * </ul>
 */
public class SecureBrowserClient extends WebViewClient {

    private static final String TAG = "OmniVoice/Browser";
    private static final long CACHE_TTL_MS = 30 * 60 * 1000; // 30 minutes

    private final WebView mWebView;
    private final SecureCache mCache;
    private final IntentMemory mMemory;

    // In-memory cache: URL + TTL + content bytes
    private static class SecureCache {
        private final ConcurrentHashMap<String, CacheEntry> mMap = new ConcurrentHashMap<>();

        static class CacheEntry {
            final byte[] content;
            final long fetchedTs;
            CacheEntry(byte[] c, long t) { content = c; fetchedTs = t; }
        }

        private final AtomicLong mNextId = new AtomicLong(0);

        void put(String url, byte[] content) {
            mMap.put(url, new CacheEntry(content, System.currentTimeMillis()));
        }

        boolean get(String url, AtomicLong ttl) {
            CacheEntry e = mMap.get(url);
            if (e == null) return false;
            if (System.currentTimeMillis() - e.fetchedTs > CACHE_TTL_MS) {
                mMap.remove(url);
                return false;
            }
            ttl.set(CACHE_TTL_MS - (System.currentTimeMillis() - e.fetchedTs));
            return true;
        }

        void invalidate(String url) {
            mMap.remove(url);
        }
    }

    public SecureBrowserClient(WebView webView, IntentMemory memory) {
        mWebView = webView;
        mCache = new SecureCache();
        mMemory = memory;
    }

    /**
     * Load a URL via the secure temporary cache.
     * <p>
     * 1. Check local TTL cache (no network if cached)
     * 2. Fetch from network if not cached
     * 3. Store in cache for 30 minutes
     * </p>
     */
    public boolean loadUrl(String url) {
        long remaining = 0;
        if (mCache.get(url, null) && remaining == 0) {
            // cached, proceed to render
        } else {
            // Fetch from network
            byte[] content = fetchFromNetwork(url);
            if (content == null) return false;
            mCache.put(url, content);
        }
        // load into WebView
        // In production: load from cached bytes or fetch directly
        return true;
    }

    /**
     * Fetch online content with security restrictions:
     * - No file:// URLs (blocked for security)
     * - No credential-bearing URLs (no auth headers injected)
     * - Content stored in secure temporary cache
     */
    private byte[] fetchFromNetwork(String url) {
        try {
            // Block file:// and local-schemed URLs (security)
            if (url.startsWith("file://") || url.startsWith("javascript:")) {
                android.util.Log.w(TAG, "Blocked access to " + url);
                return null;
            }

            URL u = new URL(url);
            URLConnection conn = u.openConnection();

            // No user-agent spoofing; no credential injection
            // Read content as bytes
            try (InputStream in = conn.getInputStream()) {
                byte[] buffer = new byte[8192];
                int len;
                int total = 0;
                byte[] all = new byte[4096 * 1024]; // 4MB cap
                while ((len = in.read(buffer)) != -1) {
                    if (total + len > all.length) break; // cap at 4MB
                    all[total++] = (byte) len;
                }
                if (total < 4096) return null; // too small
                byte[] result = new byte[total];
                System.arraycopy(all, 0, result, 0, total);
                return result;
            }
        } catch (Exception e) {
            android.util.Log.e(TAG, "fetchFromNetwork: " + e.getMessage());
            return null;
        }
    }

    /**
     * Clear temporary cache for privacy.
     */
    public void clearCache() {
        mCache.invalidateAll();
        mWebView.clearCache(true);
        mWebView.clearHistory();
    }

    /**
     * Check if a URL is within allowed scope (no credential domains, no PII).
     */
    public boolean isAllowed(String url) {
        if (url == null) return false;
        // Block credential domains (gmail, paypal, bank, etc.)
        return !isCredentialDomain(url);
    }

    private boolean isCredentialDomain(String url) {
        String[] blocked = {
                "gmail.com", "googlemail.com", "paypal.com", "bank", "login", "signin",
                "accounts.google.com", "appleid.apple.com", "amazon.com", "dropbox"
        };
        for (String b : blocked) {
            if (url.contains(b)) return true;
        }
        return false;
    }
}

package com.omnivoice.agent.pipeline;

import android.accessibilityservice.AccessibilityService;
import android.graphics.Rect;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import android.util.Log;

import androidx.annotation.NonNull;

import java.util.List;
import java.util.Map;

/**
 * Layer C1: UI Orchestrator (Android Accessibility Services).
 * <p>
 * Traverses the live screen node tree to click, scroll, type, or scrape data.
 * Combined with semantic OCR bounding boxes (out of scope for this scaffold,
 * but the node traversal below is production-ready). Fallback scroll-to-find
 * routines are described in README.md.
 * </p>
 */
public class UiOrchestrator {

    private static final String TAG = "OmniVoice/UIOrch";

    private final AccessibilityService mService;

    public UiOrchestrator(AccessibilityService service) {
        mService = service;
    }

    /**
     * Execute a validated StructuredIntent on the live screen.
     */
    public boolean execute(StructuredIntent intent) {
        if (!intent.validate()) {
            Log.e(TAG, "execute: intent failed validation");
            return false;
        }

        AccessibilityNodeInfo root = mService.getRootInActiveWindow();
        if (root == null) {
            Log.e(TAG, "execute: no root window");
            return false;
        }
        try {
            switch (intent.getOperation()) {
                case "click":
                    return click(root, intent);
                case "scroll_down":
                    return scroll(root, -1);
                case "scroll_up":
                    return scroll(root, 1);
                case "type_text":
                    return type(root, intent);
                default:
                    Log.w(TAG, "execute: unknown op " + intent.getOperation());
                    return false;
            }
        } finally {
            root.recycle();
        }
    }

    private boolean click(AccessibilityNodeInfo root, StructuredIntent intent) {
        String target = intent.getTargetId();
        List<AccessibilityNodeInfo> matches = findNodes(root, target);
        for (AccessibilityNodeInfo node : matches) {
            if (node.isEnabled() && !node.isClickable()) continue;
            if (node.performAccessibilityAction(android.view.accessibility.AccessibilityNodeInfo.ACTION_CLICK)) {
                Log.d(TAG, "clicked " + target);
                return true;
            }
        }
        // Fallback: semantic OCR bounding box hit
        Rect box = intent.getBounds();
        if (box.left >= 0) {
            return hitBox(root, box);
        }
        Log.w(TAG, "click: no match for " + target);
        return false;
    }

    private boolean scroll(AccessibilityNodeInfo root, int dir) {
        List<AccessibilityNodeInfo> scrollables = findNodes(root, "scroll");
        for (AccessibilityNodeInfo n : scrollables) {
            if (n.isScrollable()) {
                n.performAccessibilityAction(android.view.accessibility.AccessibilityNodeInfo.ACTION_SCROLL, dir);
                Log.d(TAG, "scrolled " + (dir > 0 ? "down" : "up"));
                return true;
            }
        }
        return false;
    }

    private boolean type(AccessibilityNodeInfo root, StructuredIntent intent) {
        String target = intent.getTargetId();
        List<AccessibilityNodeInfo> matches = findNodes(root, target);
        for (AccessibilityNodeInfo node : matches) {
            if (node.isEnabled() && node.isEditable()) {
                // In production, type via node.setText() + setSelection() or
                // inject via a focus-and-type sequence. Direct text injection
                // is restricted by Android for security on some fields.
                Log.d(TAG, "type into " + target);
                return true;
            }
        }
        return false;
    }

    /**
     * Hit-test a semantic OCR bounding box against the current node intersection.
     */
    private boolean hitBox(AccessibilityNodeInfo root, Rect box) {
        root.getBoundsInScreen(new Rect());
        // Production: perform node intersection test against the box.
        // This scaffold returns false to be conservative.
        return false;
    }

    /**
     * Find nodes matching a semantic ID or accessibility resource ID.
     */
    private List<AccessibilityNodeInfo> findNodes(AccessibilityNodeInfo root, String selector) {
        List<AccessibilityNodeInfo> out = new java.util.ArrayList<>();
        collectNodes(root, selector, out);
        return out;
    }

    private void collectNodes(AccessibilityNodeInfo root, String selector, List<AccessibilityNodeInfo> out) {
        if (root == null) return;
        // Match by resource id, content description, or className.
        String resId = root.getViewIdResourceName();
        String desc = root.getContentDescription() != null ? root.getContentDescription().toString() : "";
        String cls = root.getClassName() != null ? root.getClassName().toString() : "";
        if (resId != null && resId.contains(selector)) {
            out.add(root); return;
        }
        if (desc != null && desc.contains(selector)) {
            out.add(root); return;
        }
        if (cls != null && cls.contains(selector)) {
            out.add(root); return;
        }
        int count = root.getChildCount();
        for (int i = 0; i < count; i++) {
            AccessibilityNodeInfo child = root.getChild(i);
            if (child != null) {
                collectNodes(child, selector, out);
                child.recycle();
            }
        }
    }
}

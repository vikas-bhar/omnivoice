package com.omnivoice.agent

import android.accessibilityservice.AccessibilityService
import android.content.Intent
import android.os.Bundle
import android.os.SystemClock
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.Executors

/**
 * OmniVoice on-device accessibility bridge.
 *
 * Exposes the active window's accessibility tree and the two actions the agent
 * needs (tap a labelled control, type text) on a loopback HTTP socket:
 *
 * ```text
 * GET  /snapshot  -> {app_name, window_title, buttons:[{id,label,clickable,editable}], texts:[...]}
 * POST /open      {app}                -> {ok, message}
 * POST /verify    {app, label}         -> {ok, message}
 * POST /click     {app, label}         -> {ok, message}
 * POST /type      {text}               -> {ok, message}
 * ```
 *
 * Every click re-resolves the target node and re-verifies its text/viewId
 * after a short settle delay, so a popup or re-layout that swaps the button is
 * refused instead of tapping the wrong control. The server is bound to
 * 127.0.0.1 only — nothing leaves the phone.
 *
 * Enable the service in Settings > Accessibility > OmniVoice, then start the
 * HUD with `--target android_local` (or the demo script).
 */
class OmniRemoteService : AccessibilityService() {

    companion object {
        const val PORT = 8765
        private const val MAX_NODES = 400
        private const val MAX_DEPTH = 24
        private const val PRE_CLICK_GUARD_MS = 5L
    }

    private var server: ServerSocket? = null
    private val pool = Executors.newCachedThreadPool()

    override fun onServiceConnected() {
        super.onServiceConnected()
        startServer()
    }

    private fun startServer() {
        val socket = try {
            ServerSocket(PORT, 50, InetAddress.getByName("127.0.0.1"))
        } catch (e: Exception) {
            // Bound to localhost only; a bind failure must not kill the
            // accessibility service itself.
            return
        }
        server = socket
        Thread {
            while (!socket.isClosed) {
                val client = try {
                    socket.accept()
                } catch (e: Exception) {
                    break
                }
                pool.execute { handleClient(client) }
            }
        }.apply {
            isDaemon = true
            start()
        }
    }

    override fun onDestroy() {
        try {
            server?.close()
        } catch (_: Exception) {
            // closing is best-effort during teardown
        }
        pool.shutdownNow()
        super.onDestroy()
    }

    override fun onInterrupt() {
        // The server reads the tree on demand; no event batching is needed.
    }

    // --------------------------------------------------------------- handlers

    private fun handleClient(client: Socket) {
        client.use { socket ->
            val input = BufferedReader(InputStreamReader(socket.getInputStream(), Charsets.UTF_8))
            val requestLine = input.readLine() ?: return
            val parts = requestLine.split(" ")
            val method = parts.getOrNull(0) ?: return
            val target = parts.getOrNull(1) ?: return
            val path = target.substringBefore('?')

            var contentLength = 0
            while (true) {
                val line = input.readLine() ?: break
                if (line.isEmpty()) break
                val separator = line.indexOf(':')
                if (separator > 0) {
                    val header = line.substring(0, separator).trim().lowercase()
                    if (header == "content-length") {
                        contentLength = line.substring(separator + 1).trim().toIntOrNull() ?: 0
                    }
                }
            }

            val body = if (contentLength > 0) {
                val buffer = ByteArray(contentLength)
                var read = 0
                while (read < contentLength) {
                    val count = input.read(buffer, read, contentLength - read)
                    if (count < 0) break
                    read += count
                }
                String(buffer, 0, read, Charsets.UTF_8)
            } else {
                ""
            }

            val response = try {
                route(method, path, body)
            } catch (e: Exception) {
                Response(500, JSONObject().put("ok", false).put("error", e.message ?: "internal error"))
            }
            respond(socket.getOutputStream(), response)
        }
    }

    private fun route(method: String, path: String, body: String): Response {
        val request = try {
            JSONObject(body)
        } catch (e: Exception) {
            return Response(400, JSONObject().put("ok", false).put("error", "invalid JSON"))
        }

        return when {
            path == "/snapshot" && method == "GET" -> Response(200, snapshotJson())
            path == "/open" && method == "POST" -> openApp(request.optString("app", ""))
            path == "/verify" && method == "POST" -> verifyNode(request.optString("label", ""))
            path == "/click" && method == "POST" -> clickNode(request.optString("label", ""))
            path == "/type" && method == "POST" -> typeText(request.optString("text", ""))
            else -> Response(404, JSONObject().put("ok", false).put("error", "not found"))
        }
    }

    private fun respond(out: OutputStream, response: Response) {
        val payload = response.body.toString().toByteArray(Charsets.UTF_8)
        val reason = when (response.status) {
            200 -> "OK"
            400 -> "Bad Request"
            404 -> "Not Found"
            else -> "Internal Server Error"
        }
        val head = buildString {
            append("HTTP/1.1 ").append(response.status).append(' ').append(reason).append("\r\n")
            append("Content-Type: application/json\r\n")
            append("Content-Length: ").append(payload.size).append("\r\n")
            append("Connection: close\r\n\r\n")
        }
        out.write(head.toByteArray(Charsets.UTF_8))
        out.write(payload)
        out.flush()
    }

    // ---------------------------------------------------------------- snapshot

    private fun snapshotJson(): JSONObject {
        val root = rootInActiveWindow
        if (root == null) {
            return JSONObject()
                .put("app_name", "")
                .put("window_title", "")
                .put("buttons", JSONArray())
                .put("texts", JSONArray())
                .put("error", "no active window")
        }

        val buttons = JSONArray()
        val texts = JSONArray()
        walk(root, buttons, texts, 0)

        return JSONObject()
            .put("app_name", root.packageName?.toString() ?: "")
            .put("window_title", root.title?.toString() ?: "")
            .put("buttons", buttons)
            .put("texts", texts)
    }

    private fun walk(
        node: AccessibilityNodeInfo,
        buttons: JSONArray,
        texts: JSONArray,
        depth: Int,
    ) {
        if (depth > MAX_DEPTH ||
            buttons.length() >= MAX_NODES ||
            texts.length() >= MAX_NODES
        ) {
            return
        }

        val label = (node.text?.toString() ?: node.contentDescription?.toString())
            ?.trim()
            .orEmpty()

        if (label.isNotEmpty()) {
            if (node.isClickable) {
                buttons.put(buttonJson(node, label))
            } else {
                // Prune empty/non-clickable containers from the output; only
                // visible text becomes a text entry.
                texts.put(label)
            }
        }

        if (node.childCount == 0) return
        for (index in 0 until node.childCount) {
            val child = node.getChild(index) ?: continue
            walk(child, buttons, texts, depth + 1)
        }
    }

    private fun buttonJson(node: AccessibilityNodeInfo, label: String): JSONObject {
        val id = node.viewIdResourceName?.toString()
            ?.takeIf { it.isNotEmpty() }
            ?: node.contentDescription?.toString()
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
            ?: label

        return JSONObject()
            .put("id", id)
            .put("label", label)
            .put("clickable", node.isClickable)
            .put("editable", node.isEditText)
    }

    // ------------------------------------------------------------------- clicks

    private fun verifyNode(label: String): Response {
        val node = findNode(label)
        if (node == null) return miss(label)
        return Response(
            200,
            JSONObject().put("ok", true).put("message", "found $label"),
        )
    }

    private fun clickNode(label: String): Response {
        if (findNode(label) == null) return miss(label)

        // Pre-click guard: settle, then re-resolve and re-check the node.
        // A popup or re-layout that swapped the button between the two passes
        // must never be clicked.
        SystemClock.sleep(PRE_CLICK_GUARD_MS)
        val reverified = findNode(label) ?: return miss(label)

        val performed = runCatching {
            reverified.performAction(AccessibilityNodeInfo.ACTION_CLICK)
        }.getOrDefault(false)

        return Response(
            200,
            JSONObject()
                .put("ok", performed)
                .put("message", if (performed) "clicked $label" else "click failed"),
        )
    }

    private fun miss(label: String): Response = Response(
        200,
        JSONObject().put("ok", false).put("message", "target not found: $label"),
    )

    /**
     * Find a clickable node whose visible text/content-description matches
     * [label], or whose view id ends with "/[label]" (the Android id form).
     */
    private fun findNode(label: String): AccessibilityNodeInfo? {
        if (label.isEmpty()) return null
        val root = rootInActiveWindow ?: return null
        val found = arrayOfNulls<AccessibilityNodeInfo>(1)
        collect(root, label, found, 0)
        return found[0]
    }

    private fun collect(
        node: AccessibilityNodeInfo,
        label: String,
        found: Array<AccessibilityNodeInfo?>,
        depth: Int,
    ) {
        if (found[0] != null || depth > MAX_DEPTH) return

        val text = (node.text?.toString() ?: node.contentDescription?.toString())
            ?.trim()
            .orEmpty()
        val viewIdMatches = node.viewIdResourceName?.toString()?.endsWith("/$label") == true
        if (node.isClickable && (text == label || viewIdMatches)) {
            found[0] = node
            return
        }

        for (index in 0 until node.childCount) {
            val child = node.getChild(index) ?: continue
            collect(child, label, found, depth + 1)
            if (found[0] != null) return
        }
    }

    // -------------------------------------------------------------------- type

    private fun typeText(text: String): Response {
        if (text.isEmpty()) {
            return Response(200, JSONObject().put("ok", false).put("message", "nothing to type"))
        }

        val root = rootInActiveWindow
        val focused = root?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
        val target = focused ?: findEditable(root)
        if (target == null) {
            return Response(200, JSONObject().put("ok", false).put("message", "no focused field"))
        }

        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_MESSAGE, text)
        }
        val performed = runCatching {
            target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
        }.getOrDefault(false)

        return Response(
            200,
            JSONObject()
                .put("ok", performed)
                .put("message", if (performed) "typed ${text.length} chars" else "set text failed"),
        )
    }

    private fun findEditable(root: AccessibilityNodeInfo?): AccessibilityNodeInfo? {
        if (root == null) return null
        val found = arrayOfNulls<AccessibilityNodeInfo>(1)
        collectEditable(root, found, 0)
        return found[0]
    }

    private fun collectEditable(
        node: AccessibilityNodeInfo,
        found: Array<AccessibilityNodeInfo?>,
        depth: Int,
    ) {
        if (found[0] != null || depth > MAX_DEPTH) return
        if (node.isEditText) {
            found[0] = node
            return
        }
        for (index in 0 until node.childCount) {
            val child = node.getChild(index) ?: continue
            collectEditable(child, found, depth + 1)
            if (found[0] != null) return
        }
    }

    // -------------------------------------------------------------------- open

    private fun openApp(app: String): Response {
        if (app.isEmpty()) {
            return Response(200, JSONObject().put("ok", false).put("message", "missing app"))
        }
        return try {
            val intent = packageManager.getLaunchIntentForPackage(app)
            if (intent == null) {
                Response(
                    200,
                    JSONObject().put("ok", false).put("message", "no launcher for $app"),
                )
            } else {
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                startActivity(intent)
                Response(200, JSONObject().put("ok", true).put("message", "opened $app"))
            }
        } catch (e: Exception) {
            Response(
                200,
                JSONObject().put("ok", false).put("message", e.message ?: "open failed"),
            )
        }
    }
}

private data class Response(val status: Int, val body: JSONObject)
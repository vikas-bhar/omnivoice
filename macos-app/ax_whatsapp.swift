// ax_whatsapp — fast WhatsApp Desktop AX helpers built on ApplicationServices.
//
// Build:
//   swiftc -O macos-app/ax_whatsapp.swift -o bin/ax_whatsapp
//
// Commands:
//   focus-search              click the sidebar AXSearchField (left 45%)
//   select-result <contact>   click the matching chat row below the search and print the active header
//   read-header               print the active chat header / selected row
//
// The binary is deliberately small and -O compiled: WhatsApp's AX tree is
// traversed in-process, with a depth/node cap, instead of paying for an
// osascript process and a full AppleScript traversal.

import Foundation
import AppKit
import ApplicationServices
import CoreGraphics

let whatsappBundleID = ProcessInfo.processInfo.environment["AX_WHATSAPP_BUNDLE_ID"] ?? "net.whatsapp.WhatsApp"
let maxDepth = 60
let maxNodes = 4000
let sidebarFraction: CGFloat = 0.45
let topHalfFraction: CGFloat = 0.50

let hiddenFormatCharacters: Set<Character> = [
    "\u{200B}", "\u{200C}", "\u{200D}", "\u{200E}", "\u{200F}",
    "\u{061C}", "\u{2066}", "\u{2067}", "\u{2068}", "\u{2069}",
]

func cleanText(_ value: String) -> String {
    let filtered = value.filter { !hiddenFormatCharacters.contains($0) }
    return filtered
        .components(separatedBy: .whitespacesAndNewlines)
        .filter { !$0.isEmpty }
        .joined(separator: " ")
}

func copyAttribute(_ element: AXUIElement, _ attribute: CFString) -> CFTypeRef? {
    var value: CFTypeRef?
    let error = AXUIElementCopyAttributeValue(element, attribute, &value)
    guard error == .success else { return nil }
    return value
}

func stringAttribute(_ element: AXUIElement, _ attribute: CFString) -> String? {
    guard let value = copyAttribute(element, attribute) else { return nil }
    return value as? String
}

func boolAttribute(_ element: AXUIElement, _ attribute: CFString) -> Bool? {
    guard let value = copyAttribute(element, attribute) else { return nil }
    return value as? Bool
}

func frameAttribute(_ element: AXUIElement) -> CGRect? {
    guard let position = positionAttribute(element), let size = sizeAttribute(element) else {
        return nil
    }
    return CGRect(origin: position, size: size)
}

func positionAttribute(_ element: AXUIElement) -> CGPoint? {
    guard let value = copyAttribute(element, kAXPositionAttribute as CFString) else { return nil }
    let axValue = value as! AXValue
    var point = CGPoint.zero
    guard AXValueGetValue(axValue, .cgPoint, &point) else { return nil }
    return point
}

func sizeAttribute(_ element: AXUIElement) -> CGSize? {
    guard let value = copyAttribute(element, kAXSizeAttribute as CFString) else { return nil }
    let axValue = value as! AXValue
    var size = CGSize.zero
    guard AXValueGetValue(axValue, .cgSize, &size) else { return nil }
    return size
}

func frame(_ element: AXUIElement) -> CGRect? {
    if let frame = frameAttribute(element) { return frame }
    guard let position = positionAttribute(element), let size = sizeAttribute(element) else {
        return nil
    }
    return CGRect(origin: position, size: size)
}

func role(_ element: AXUIElement) -> String {
    stringAttribute(element, kAXRoleAttribute as CFString) ?? ""
}

func subrole(_ element: AXUIElement) -> String {
    stringAttribute(element, kAXSubroleAttribute as CFString) ?? ""
}

func children(_ element: AXUIElement) -> [AXUIElement] {
    guard let value = copyAttribute(element, kAXChildrenAttribute as CFString) else { return [] }
    return value as? [AXUIElement] ?? []
}

func text(_ element: AXUIElement) -> String {
    let name = stringAttribute(element, kAXTitleAttribute as CFString) ?? ""
    let description = stringAttribute(element, kAXDescriptionAttribute as CFString) ?? ""
    let value = stringAttribute(element, kAXValueAttribute as CFString) ?? ""
    let placeholder = stringAttribute(element, kAXPlaceholderValueAttribute as CFString) ?? ""
    return cleanText([name, description, value, placeholder].joined(separator: "\n"))
}

func rowTitleParts(_ element: AXUIElement) -> (title: String, description: String) {
    let name = stringAttribute(element, kAXTitleAttribute as CFString) ?? ""
    let description = stringAttribute(element, kAXDescriptionAttribute as CFString) ?? ""
    return (cleanText(name), cleanText(description))
}

/// AXTitle/AXDescription only. Value/preview is intentionally excluded so a
/// chat row whose last message merely mentions the contact is not mistaken
/// for the contact's chat.
func rowTitle(_ element: AXUIElement) -> String {
    let parts = rowTitleParts(element)
    return cleanText([parts.title, parts.description].joined(separator: "\n"))
}

func windows(_ app: AXUIElement) -> [AXUIElement] {
    guard let value = copyAttribute(app, kAXWindowsAttribute as CFString) else { return [] }
    return value as? [AXUIElement] ?? []
}

func isMinimized(_ window: AXUIElement) -> Bool {
    boolAttribute(window, kAXMinimizedAttribute as CFString) ?? false
}

func frontWindow(pid: pid_t) -> AXUIElement? {
    let appAX = AXUIElementCreateApplication(pid)
    let list = windows(appAX)
    guard !list.isEmpty else { return nil }
    return list.first(where: { element in !isMinimized(element) }) ?? list.first
}

func activateWhatsApp() -> pid_t? {
    if let pidString = ProcessInfo.processInfo.environment["AX_WHATSAPP_PID"],
       let pid = pid_t(pidString) {
        if let app = NSRunningApplication(processIdentifier: pid) {
            _ = app.activate()
            Thread.sleep(forTimeInterval: 0.3)
        }
        return pid
    }
    let apps = NSRunningApplication.runningApplications(withBundleIdentifier: whatsappBundleID)
    guard !apps.isEmpty else { return nil }
    // Prefer the UI instance that actually exposes windows; a stale/background
    // instance with no AX windows must not be chosen just because it is first.
    let withWindows = apps.filter { app in
        !windows(AXUIElementCreateApplication(app.processIdentifier)).isEmpty
    }
    let app = withWindows.first { $0.isActive }
        ?? withWindows.first
        ?? apps.first { $0.isActive }
        ?? apps.first
    guard let app else { return nil }
    _ = app.activate()
    Thread.sleep(forTimeInterval: 0.15)
    return app.processIdentifier
}

struct SearchTarget {
    let element: AXUIElement
    let clickPoint: CGPoint
    let bottom: CGFloat
    let order: Int
}

func searchClickPoint(_ window: AXUIElement, _ element: AXUIElement) -> (point: CGPoint, bottom: CGFloat) {
    guard let windowFrame = frame(window) else {
        return (CGPoint(x: 278.5, y: 107), 125)
    }
    if let elementFrame = frame(element),
       elementFrame.midX >= windowFrame.minX,
       elementFrame.midX < windowFrame.minX + windowFrame.width * sidebarFraction,
       elementFrame.midY >= windowFrame.minY,
       elementFrame.midY < windowFrame.minY + windowFrame.height * topHalfFraction {
        return (CGPoint(x: elementFrame.midX, y: elementFrame.midY), elementFrame.maxY)
    }
    // Observed sidebar search frame: 107,89 343x36 within the window. Some
    // builds expose token IDs instead of a frame for the AXSearchField.
    return (CGPoint(x: windowFrame.minX + 278.5, y: windowFrame.minY + 107),
            windowFrame.minY + 125)
}

func findSearchField(_ window: AXUIElement) -> SearchTarget? {
    guard let windowFrame = frame(window) else { return nil }
    let leftLimit = windowFrame.minX + windowFrame.width * sidebarFraction
    var order = 0

    func visit(_ element: AXUIElement, depth: Int) -> SearchTarget? {
        if depth > maxDepth || order >= maxNodes { return nil }
        order += 1

        if subrole(element) == "AXSearchField" {
            let pointInfo = searchClickPoint(window, element)
            return SearchTarget(
                element: element,
                clickPoint: pointInfo.point,
                bottom: pointInfo.bottom,
                order: order
            )
        }

        // Some builds expose the sidebar field without AXSubrole. Accept a
        // Search-labelled element only when it is still in the left 45%.
        if subrole(element) != "AXSearchField" {
            let elementText = text(element)
            if elementText.localizedCaseInsensitiveContains("Search"),
               let elementFrame = frame(element),
               elementFrame.midX >= windowFrame.minX,
               elementFrame.midX < leftLimit,
               elementFrame.midY >= windowFrame.minY,
               elementFrame.midY < windowFrame.minY + windowFrame.height * topHalfFraction {
                let pointInfo = searchClickPoint(window, element)
                return SearchTarget(
                    element: element,
                    clickPoint: pointInfo.point,
                    bottom: pointInfo.bottom,
                    order: order
                )
            }
        }

        for child in children(element) {
            if let found = visit(child, depth: depth + 1) { return found }
        }
        return nil
    }

    return visit(window, depth: 0)
}

func click(_ point: CGPoint) {
    let down = CGEvent(source: nil)
    down?.type = .leftMouseDown
    down?.location = point
    let up = CGEvent(source: nil)
    up?.type = .leftMouseUp
    up?.location = point
    down?.post(tap: .cghidEventTap)
    Thread.sleep(forTimeInterval: 0.03)
    up?.post(tap: .cghidEventTap)
}

func press(_ element: AXUIElement) -> Bool {
    AXUIElementPerformAction(element, kAXPressAction as CFString) == .success
}

func pressKey(_ key: CGKeyCode, modifiers: CGEventFlags = []) {
    let down = CGEvent(keyboardEventSource: nil, virtualKey: key, keyDown: true)
    down?.flags = modifiers
    down?.post(tap: .cghidEventTap)
    let up = CGEvent(keyboardEventSource: nil, virtualKey: key, keyDown: false)
    up?.flags = modifiers
    up?.post(tap: .cghidEventTap)
}

func typeText(_ string: String) {
    for character in string {
        guard let scalar = character.unicodeScalars.first else { continue }
        var chars = [UniChar](repeating: UniChar(scalar.value), count: 1)
        guard let down = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: true),
              let up = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: false)
        else { continue }
        down.keyboardSetUnicodeString(stringLength: 1, unicodeString: &chars)
        up.keyboardSetUnicodeString(stringLength: 1, unicodeString: &chars)
        down.post(tap: .cghidEventTap)
        up.post(tap: .cghidEventTap)
        Thread.sleep(forTimeInterval: 0.01)
    }
}

func prepareSearchField(_ search: SearchTarget, contact: String) {
    let current = stringAttribute(search.element, kAXValueAttribute as CFString) ?? ""
    let trimmed = current.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.caseInsensitiveCompare(contact) == .orderedSame {
        return
    }
    click(search.clickPoint)
    Thread.sleep(forTimeInterval: 0.15)
    pressKey(0x00, modifiers: .maskCommand) // Select all
    Thread.sleep(forTimeInterval: 0.05)
    pressKey(0x33) // Delete
    Thread.sleep(forTimeInterval: 0.1)
    typeText(contact)
    Thread.sleep(forTimeInterval: 0.35)
}

func readContext(pid: pid_t, fallback: AXUIElement) -> (header: String, selected: String) {
    let window = frontWindow(pid: pid) ?? fallback
    let header = readHeader(window)
    let selected = header.isEmpty ? readSelectedRow(window) : header
    return (header, selected)
}

func readContext(_ window: AXUIElement) -> (header: String, selected: String) {
    let header = readHeader(window)
    let selected = header.isEmpty ? readSelectedRow(window) : header
    return (header, selected)
}

struct RowCandidate {
    let element: AXUIElement
    let frame: CGRect
    let text: String
    let role: String
    let score: Int
}

func rowScore(text: String, role: String, contact: String) -> Int {
    let lower = text.lowercased()
    let target = contact.lowercased()
    var score = 0
    if lower == target { score += 100 }
    if lower.contains(target) { score += 60 }
    // Prefer the row whose title (first segment/prefix) is the contact over a
    // row whose preview merely mentions the name elsewhere.
    if lower.hasPrefix(target) { score += 100 }
    let firstSegment = lower.split(separator: ",").first.map { $0.lowercased() } ?? lower
    if firstSegment == target { score += 220 }
    if firstSegment.contains(target) { score += 120 }
    if lower.prefix(80).contains(target) { score += 80 }
    if role.contains("button") || role.contains("row") || role.contains("cell") {
        score += 20
    }
    if lower.contains("http") || lower.contains("www.") || lower.contains(".com") {
        score -= 60
    }
    let mediaExtensions = [".mp4", ".mov", ".jpg", ".jpeg", ".png", ".gif", ".pdf"]
    if mediaExtensions.contains(where: lower.contains) || lower.contains(" mb")
        || lower.contains("document") || lower.contains("received from") {
        score -= 40
    }
    return score
}

func collectRows(_ window: AXUIElement, searchBottom: CGFloat, contact: String)
    -> [RowCandidate]
{
    guard let windowFrame = frame(window) else { return [] }
    let leftLimit = windowFrame.minX + windowFrame.width * sidebarFraction
    var titleCandidates: [RowCandidate] = []
    var descriptionCandidates: [RowCandidate] = []
    var textCandidates: [RowCandidate] = []
    var allRows: [(text: String, role: String, y: CGFloat, x: CGFloat)] = []
    var order = 0

    func visit(_ element: AXUIElement, depth: Int) {
        if depth > maxDepth || order >= maxNodes { return }
        order += 1

        let elementRole = role(element).lowercased()
        // Chat rows are AXButton/AXRow/AXCell here. AXGroup containers can
        // contain the contact in their subtree but click somewhere else.
        let isRow = elementRole.contains("row")
            || elementRole.contains("cell")
            || elementRole.contains("button")
        if isRow, let elementFrame = frame(element) {
            allRows.append((text: text(element), role: elementRole, y: elementFrame.minY, x: elementFrame.minX))

            let isScrollbar = elementRole.contains("scrollbar")
            let parts = rowTitleParts(element)
            let titleText = parts.title
            let firstSegment = titleText.lowercased()
                .split(separator: ",")
                .first
                .map { $0.lowercased() } ?? titleText.lowercased()
            let rowTitleText = rowTitle(element)
            let combinedFirst = rowTitleText.lowercased()
                .split(separator: ",")
                .first
                .map { $0.lowercased() } ?? rowTitleText.lowercased()
            let isSectionHeader = badTitles.contains(firstSegment)
                || badTitles.contains(combinedFirst)
                || actionTitles.contains(firstSegment)
                || actionTitles.contains(combinedFirst)
                || firstSegment.contains("section header")
                || combinedFirst.contains("section header")
                || titleText.lowercased().contains("section header")
                || text(element).lowercased().contains("section header")
            let isInSidebar = elementFrame.midX < leftLimit
            let isBelowSearch = elementFrame.minY >= searchBottom - 1
            let isInWindow = elementFrame.minX >= windowFrame.minX - 1
                && elementFrame.maxX <= windowFrame.maxX + 8
                && elementFrame.minY < windowFrame.maxY
            if !isScrollbar && !isSectionHeader && isInSidebar && isBelowSearch && isInWindow {
                let titleMatch = parts.title.localizedCaseInsensitiveContains(contact)
                let descriptionMatch = parts.description.localizedCaseInsensitiveContains(contact)
                let fullMatch = text(element).localizedCaseInsensitiveContains(contact)
                let candidate = RowCandidate(
                    element: element,
                    frame: elementFrame,
                    text: rowTitleText,
                    role: elementRole,
                    score: rowScore(text: rowTitleText, role: elementRole, contact: contact)
                )
                if titleMatch {
                    titleCandidates.append(candidate)
                } else if descriptionMatch {
                    descriptionCandidates.append(candidate)
                } else if fullMatch {
                    textCandidates.append(candidate)
                }
            }
        }

        for child in children(element) {
            visit(child, depth: depth + 1)
        }
    }

    visit(window, depth: 0)
    // Prefer AXTitle/AXDescription matches over rows whose preview merely
    // mentions the contact elsewhere (e.g. a chat row whose last message
    // quotes the name).
    var candidates = titleCandidates.isEmpty
        ? (descriptionCandidates.isEmpty ? textCandidates : descriptionCandidates)
        : titleCandidates
    candidates.sort { candidate, other in
        if candidate.score != other.score { return candidate.score > other.score }
        return candidate.frame.minY < other.frame.minY
    }
    if getenv("AX_WHATSAPP_DEBUG") != nil {
        print("DBG window \(windowFrame) searchBottom \(searchBottom) allRows \(allRows.count) candidates \(candidates.count) title \(titleCandidates.count) desc \(descriptionCandidates.count) text \(textCandidates.count)")
        for row in allRows.prefix(80) {
            print("DBGROW y=\(row.y) x=\(row.x) role=\(row.role) text=\(row.text.prefix(100))")
        }
    }
    return candidates
}

let badTitles: Set<String> = [
    "today", "yesterday", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "all", "favorites", "chats", "groups",
    "unread", "archived", "starred", "status", "notifications",
]

let actionTitles: Set<String> = [
    "share media", "edit", "more", "new chat", "close search",
    "view more groups in the community", "go to most recent message",
    "emoji picker", "voice message",
]

func isBadTitle(_ value: String) -> Bool {
    let lower = value.lowercased()
    if badTitles.contains(lower) { return true }
    if lower.contains(" of ") && lower.count < 40 { return true }
    return false
}

func readSelectedRow(_ window: AXUIElement) -> String {
    var order = 0
    var candidates: [(text: String, role: String, y: CGFloat, isRow: Bool)] = []

    func visit(_ element: AXUIElement, depth: Int) {
        if depth > maxDepth || order >= maxNodes { return }
        order += 1

        if boolAttribute(element, kAXSelectedAttribute as CFString) == true,
           let elementFrame = frame(element) {
            let elementText = text(element)
            let lowerRole = role(element).lowercased()
            let isRow = lowerRole.contains("button")
                || lowerRole.contains("row")
                || lowerRole.contains("cell")
            if !elementText.isEmpty, !isBadTitle(elementText), elementText.count < 300 {
                candidates.append(
                    (elementText, lowerRole, elementFrame.minY, isRow)
                )
            }
        }

        for child in children(element) {
            visit(child, depth: depth + 1)
        }
    }

    visit(window, depth: 0)
    candidates.sort {
        if $0.isRow != $1.isRow { return $0.isRow && !$1.isRow }
        if $0.text.count != $1.text.count { return $0.text.count < $1.text.count }
        return $0.y < $1.y
    }
    return candidates.first?.text ?? ""
}

func readSelected(_ window: AXUIElement) -> String {
    var order = 0
    var best: (y: CGFloat, text: String)?

    func visit(_ element: AXUIElement, depth: Int) {
        if depth > maxDepth || order >= maxNodes { return }
        order += 1

        if boolAttribute(element, kAXSelectedAttribute as CFString) == true,
           let elementFrame = frame(element) {
            let elementText = text(element)
            if !elementText.isEmpty, !isBadTitle(elementText) {
                if best == nil || elementFrame.minY < best!.y {
                    best = (elementFrame.minY, elementText)
                }
            }
        }

        for child in children(element) {
            visit(child, depth: depth + 1)
        }
    }

    visit(window, depth: 0)
    return best?.text ?? ""
}

func readHeader(_ window: AXUIElement) -> String {
    // The selected sidebar row is the active chat; prefer it over a main-pane
    // heading that might be a message/status above the actual header.
    let selectedRow = readSelectedRow(window)
    if !selectedRow.isEmpty {
        return selectedRow
    }

    guard let windowFrame = frame(window) else { return readSelected(window) }
    let mainLeft = windowFrame.minX + windowFrame.width * 0.5
    let topLimit = windowFrame.minY + windowFrame.height * 0.75
    var order = 0
    var best: (y: CGFloat, text: String)?

    func visit(_ element: AXUIElement, depth: Int) {
        if depth > maxDepth || order >= maxNodes { return }
        order += 1

        if role(element).lowercased().contains("heading"),
           let elementFrame = frame(element),
           elementFrame.midX >= mainLeft,
           elementFrame.minY >= windowFrame.minY,
           elementFrame.minY < topLimit {
            let elementText = text(element)
            if !elementText.isEmpty, !isBadTitle(elementText) {
                if best == nil || elementFrame.minY < best!.y {
                    best = (elementFrame.minY, elementText)
                }
            }
        }

        for child in children(element) {
            visit(child, depth: depth + 1)
        }
    }

    visit(window, depth: 0)
    if let best { return best.text }
    return readSelected(window)
}

func printResult(_ header: String, _ selected: String) {
    if !header.isEmpty { print("TITLE \(header)") }
    if !selected.isEmpty { print("SELECTED \(selected)") }
    if header.isEmpty && selected.isEmpty { print("NO_TITLE") }
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data(("ERROR " + message + "\n").utf8))
    exit(1)
}

let arguments = CommandLine.arguments
guard let command = arguments.dropFirst().first else {
    print("usage: ax_whatsapp focus-search | select-result <contact> | read-header")
    exit(2)
}

func waitForWhatsAppWindow(timeout: Double) -> (pid: pid_t, window: AXUIElement)? {
    let deadline = Date().addingTimeInterval(timeout)
    while Date() < deadline {
        guard let pid = activateWhatsApp(), let window = frontWindow(pid: pid) else {
            Thread.sleep(forTimeInterval: 0.15)
            continue
        }
        return (pid, window)
    }
    return nil
}

guard let (pid, window) = waitForWhatsAppWindow(timeout: 2.0) else {
    fail("NO_WHATSAPP_WINDOW")
}

switch command {
case "focus-search":
    guard let search = findSearchField(window) else { fail("NOT_FOUND") }
    click(search.clickPoint)
    print("OK \(search.order) \(search.clickPoint.x) \(search.clickPoint.y)")

case "read-header":
    let context = readContext(pid: pid, fallback: window)
    printResult(context.header, context.selected)
    exit(context.header.isEmpty && context.selected.isEmpty ? 1 : 0)

case "select-result":
    let contact = arguments.dropFirst().dropFirst().joined(separator: " ")
    guard !contact.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
        fail("CONTACT_REQUIRED")
    }
    // The caller may already have typed the contact; ensure the field is
    // filtered for it (clearing/retyping if stale) and use the results below
    // the field rather than the full chat list.
    guard var search = findSearchField(window) else { fail("NO_SEARCH") }
    // Make sure the field is actually filtered for the requested contact;
    // the caller may already have typed it, but a standalone
    // `select-result <contact>` must not click rows from a stale query.
    var attempts = 0
    var searchValue = ""
    while attempts < 2 {
        if let fresh = findSearchField(window) {
            search = fresh
        }
        prepareSearchField(search, contact: contact)
        if let refreshed = findSearchField(window) {
            // Re-read the field after typing so the result cutoff tracks the
            // live field rather than a pre-keystroke frame.
            search = refreshed
        }
        searchValue = stringAttribute(search.element, kAXValueAttribute as CFString) ?? ""
        if searchValue.localizedCaseInsensitiveContains(contact) {
            break
        }
        attempts += 1
    }
    guard searchValue.localizedCaseInsensitiveContains(contact) else {
        fail("SEARCH_NOT_UPDATED")
    }
    if ProcessInfo.processInfo.environment["AX_WHATSAPP_DEBUG"] != nil {
        let stderr = FileHandle.standardError
        let line = "SEARCH text=\(text(search.element)) value=\(searchValue) bottom=\(search.bottom)\n"
        stderr.write(Data(line.utf8))
    }
    let candidates = collectRows(window, searchBottom: search.bottom, contact: contact)
    if ProcessInfo.processInfo.environment["AX_WHATSAPP_DEBUG"] != nil {
        let stderr = FileHandle.standardError
        for candidate in candidates.prefix(12) {
            let line = "CAND score=\(candidate.score) y=\(Int(candidate.frame.minY)) x=\(Int(candidate.frame.minX)) text=\(candidate.text.prefix(140))\n"
            stderr.write(Data(line.utf8))
        }
    }
    guard !candidates.isEmpty else { fail("NO_RESULT") }

    var lastHeader = ""
    var lastSelected = ""
    func verify() -> Bool {
        // Re-read the active chat on the same AXWindow ref, not a fresh
        // frontWindow lookup, so a window change cannot fool the check.
        let context = readContext(window)
        lastHeader = context.header
        lastSelected = context.selected
        return (lastHeader + " " + lastSelected).localizedCaseInsensitiveContains(contact)
    }

    for candidate in candidates.prefix(3) {
        if press(candidate.element) {
            Thread.sleep(forTimeInterval: 0.35)
            if verify() {
                printResult(lastHeader, lastSelected)
                exit(0)
            }
        } else {
            // AXPress unsupported on this element: centre-click it.
            click(CGPoint(x: candidate.frame.midX, y: candidate.frame.midY))
            Thread.sleep(forTimeInterval: 0.35)
            if verify() {
                printResult(lastHeader, lastSelected)
                exit(0)
            }
        }
    }
    printResult(lastHeader, lastSelected)
    exit(1)

default:
    print("usage: ax_whatsapp focus-search | select-result <contact> | read-header")
    exit(2)
}

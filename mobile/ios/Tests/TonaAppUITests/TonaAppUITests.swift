// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import XCTest

final class TonaAppUITests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    @MainActor
    private func launchApp(offline: Bool = false, locale: String = "en") -> XCUIApplication {
        let app = XCUIApplication()
        var args = ["--ui-testing", "--ui-testing-locale", locale]
        if offline {
            args.append("--ui-testing-offline")
        }
        app.launchArguments = args
        app.launch()
        return app
    }

    @MainActor
    private func selectTab(_ id: String, index: Int, in app: XCUIApplication) {
        let sidebarButton = app.buttons["tab.\(id)"]
        if sidebarButton.waitForExistence(timeout: 2) && sidebarButton.isHittable {
            sidebarButton.tap()
            return
        }
        let tabBarButton = app.tabBars.buttons.element(boundBy: index)
        XCTAssertTrue(tabBarButton.waitForExistence(timeout: 5), "Expected tab bar button at index \(index)")
        tabBarButton.tap()
    }

    @MainActor
    private func toggleOfflineMode(in app: XCUIApplication) {
        selectTab("settings", index: 4, in: app)
        let toggle = app.switches["settings.offlineModeToggle"].firstMatch
        for _ in 0..<4 {
            if toggle.exists && toggle.isHittable { break }
            app.swipeUp()
        }
        if !toggle.exists || !toggle.isHittable {
            for _ in 0..<4 {
                if toggle.exists && toggle.isHittable { break }
                app.swipeDown()
            }
        }
        XCTAssertTrue(toggle.waitForExistence(timeout: 5), "Expected Offline mode toggle in Settings")
        let innerSwitch = toggle.switches.firstMatch
        if innerSwitch.exists && innerSwitch.isHittable {
            innerSwitch.tap()
        } else {
            toggle.tap()
        }
    }

    @MainActor
    func testChatCanvasToggleAndThreadSwitching() {
        let app = launchApp(offline: false, locale: "en")

        let canvasButton = app.buttons["chat.canvasButton"]
        XCTAssertTrue(canvasButton.waitForExistence(timeout: 6), "Expected Canvas toggle button")
        canvasButton.tap()

        let canvasClose = app.buttons["canvas.closeButton"]
        XCTAssertTrue(canvasClose.waitForExistence(timeout: 4), "Expected Canvas sheet or side pane to open")
        canvasClose.tap()

        // Switch chat thread via drawer on iPhone or sidebar on iPad.
        let drawerButton = app.buttons["chat.drawerButton"]
        if drawerButton.exists && drawerButton.isHittable {
            drawerButton.tap()
        }
        let secondChat = app.buttons["chat.thread.c2"]
        XCTAssertTrue(secondChat.waitForExistence(timeout: 5), "Expected second seeded chat thread")
        secondChat.tap()

        XCTAssertTrue(
            app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "AWS Europe")).firstMatch
                .waitForExistence(timeout: 5),
            "Expected switched chat messages to render"
        )
    }

    @MainActor
    func testTodosOfflineCreateToggleReorderAndReconnectFlush() {
        let app = launchApp(offline: false, locale: "en")
        selectTab("todos", index: 1, in: app)

        // Create a task online.
        let addField = app.textFields["todos.addField"]
        XCTAssertTrue(addField.waitForExistence(timeout: 5))
        addField.tap()
        addField.typeText("Inspect flange seals")
        let addButton = app.buttons["todos.addButton"]
        if addButton.waitForExistence(timeout: 2) {
            addButton.tap()
        } else {
            addField.typeText("\n")
        }
        XCTAssertTrue(app.staticTexts["Inspect flange seals"].waitForExistence(timeout: 4))

        // Toggle done on first seeded todo and test reorder controls.
        let t1Checkbox = app.buttons["todo.checkbox.t1"]
        XCTAssertTrue(t1Checkbox.waitForExistence(timeout: 4))
        t1Checkbox.tap()

        let reorderToggle = app.buttons["todos.reorderToggle"]
        XCTAssertTrue(reorderToggle.waitForExistence(timeout: 4))
        reorderToggle.tap()
        let moveUpT2 = app.buttons["todo.moveUp.t2"]
        if moveUpT2.waitForExistence(timeout: 3) && moveUpT2.isEnabled {
            moveUpT2.tap()
        }
        reorderToggle.tap()

        // Enable Offline mode in Settings and verify banner appears.
        toggleOfflineMode(in: app)
        let offlineStatus = app.staticTexts["offline.banner.status"]
        XCTAssertTrue(offlineStatus.waitForExistence(timeout: 5), "Expected offline status banner")

        // Create and toggle a task offline, then verify pending count increments.
        selectTab("todos", index: 1, in: app)
        let offlineAddField = app.textFields["todos.addField"]
        XCTAssertTrue(offlineAddField.waitForExistence(timeout: 4))
        offlineAddField.tap()
        offlineAddField.typeText("Offline follow-up")
        if app.buttons["todos.addButton"].waitForExistence(timeout: 2) {
            app.buttons["todos.addButton"].tap()
        } else {
            offlineAddField.typeText("\n")
        }
        XCTAssertTrue(app.staticTexts["Offline follow-up"].waitForExistence(timeout: 4))
        let t2Checkbox = app.buttons["todo.checkbox.t2"]
        XCTAssertTrue(t2Checkbox.waitForExistence(timeout: 4))
        t2Checkbox.tap()

        let pendingExpectation = NSPredicate(format: "label CONTAINS '2' OR label CONTAINS 'pending'")
        expectation(for: pendingExpectation, evaluatedWith: offlineStatus)
        waitForExpectations(timeout: 5)

        // Reconnect in Settings and verify outbox flushes to 0 pending (banner disappears).
        toggleOfflineMode(in: app)
        let statusCleared = NSPredicate(format: "exists == false")
        expectation(for: statusCleared, evaluatedWith: offlineStatus)
        waitForExpectations(timeout: 6)
    }

    @MainActor
    func testNotesOfflineEditShowsPendingSyncIndicator() {
        let app = launchApp(offline: true, locale: "en")
        selectTab("notes", index: 3, in: app)

        let noteRow = app.buttons["note.row.Helios-9 Maintenance Log"]
        let noteCell = noteRow.exists ? noteRow : app.staticTexts["Helios-9 Maintenance Log"]
        XCTAssertTrue(noteCell.waitForExistence(timeout: 5))
        noteCell.tap()

        let editButton = app.buttons["note.editButton"]
        XCTAssertTrue(editButton.waitForExistence(timeout: 5))
        editButton.tap()

        let editor = app.textViews["note.editor"]
        XCTAssertTrue(editor.waitForExistence(timeout: 4))
        editor.tap()
        editor.typeText("\n- Checked torque offline")

        editButton.tap()

        let pendingBadge = app.staticTexts["note.pendingSyncBadge"]
        XCTAssertTrue(pendingBadge.waitForExistence(timeout: 5), "Expected pending sync badge after offline note edit")
    }

    @MainActor
    func testDocumentsAndChatOfflineTransparency() {
        let app = launchApp(offline: true, locale: "en")

        let chatHostNotice = app.otherElements["chat.hostOnlyBanner"]
        let chatHostText = app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "LAN or VPN")).firstMatch
        XCTAssertTrue(
            chatHostNotice.waitForExistence(timeout: 5) || chatHostText.waitForExistence(timeout: 2),
            "Expected transparent host-only notice in offline Chat"
        )
        let sendButton = app.buttons["chat.sendButton"]
        XCTAssertTrue(sendButton.exists)
        XCTAssertFalse(sendButton.isEnabled, "Send button must be disabled while offline")

        selectTab("docs", index: 2, in: app)
        let docsNotice = app.otherElements["docs.offlineNotice"]
        let docsNoticeText = app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "LAN or VPN")).firstMatch
        XCTAssertTrue(
            docsNotice.waitForExistence(timeout: 5) || docsNoticeText.waitForExistence(timeout: 2),
            "Expected offline transparency notice on Documents screen"
        )
        XCTAssertTrue(
            app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "Sonnenberg")).firstMatch
                .waitForExistence(timeout: 4),
            "Cached documents must stay readable offline"
        )
    }

    @MainActor
    func testSettingsLiveLanguageSwitchEnToDe() {
        let app = launchApp(offline: false, locale: "en")
        selectTab("settings", index: 4, in: app)

        let germanButton = app.buttons["settings.language.de"]
        XCTAssertTrue(germanButton.waitForExistence(timeout: 5), "Expected Deutsch language option")
        germanButton.tap()

        XCTAssertTrue(
            app.staticTexts["Einstellungen"].waitForExistence(timeout: 4),
            "Expected German Settings heading immediately after switching language"
        )
        XCTAssertTrue(
            app.staticTexts["Offline-Modus"].waitForExistence(timeout: 4),
            "Expected German Offline-Modus label immediately"
        )
        let todosTabGerman = app.buttons["Aufgaben"].exists || app.tabBars.buttons["Aufgaben"].exists
        XCTAssertTrue(todosTabGerman, "Expected German navigation tab label Aufgaben")
    }
}

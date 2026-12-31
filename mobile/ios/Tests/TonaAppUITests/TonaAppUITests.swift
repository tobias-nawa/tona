// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import XCTest

final class TonaAppUITests: XCTestCase {
    @MainActor
    private var app: XCUIApplication?

    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    override func tearDownWithError() throws {
        MainActor.assumeIsolated {
            if let app = self.app {
                app.terminate()
                _ = app.wait(for: .notRunning, timeout: 10)
                self.app = nil
            }
        }
        try super.tearDownWithError()
    }

    @MainActor
    private func launchApp(offline: Bool = false, locale: String = "en") -> XCUIApplication {
        let application = XCUIApplication()
        var args = ["--ui-testing", "--ui-testing-locale", locale]
        if offline {
            args.append("--ui-testing-offline")
        }
        application.launchArguments = args
        application.launch()
        app = application
        return application
    }

    @MainActor
    private func selectTab(_ id: String, index: Int, in app: XCUIApplication) {
        let sidebarButton = app.buttons["tab.\(id)"]
        if sidebarButton.waitForExistence(timeout: 3) && sidebarButton.isHittable {
            sidebarButton.tap()
            return
        }
        let tabBarButton = app.tabBars.buttons.element(boundBy: index)
        XCTAssertTrue(tabBarButton.waitForExistence(timeout: 15), "Expected tab bar button at index \(index)")
        tabBarButton.tap()
    }

    @MainActor
    private func toggleOfflineMode(in app: XCUIApplication) {
        selectTab("settings", index: 4, in: app)
        let toggle = app.switches["settings.offlineModeToggle"].firstMatch
        if !toggle.waitForExistence(timeout: 5) || !toggle.isHittable {
            for _ in 0..<4 {
                if toggle.waitForExistence(timeout: 1) && toggle.isHittable { break }
                app.swipeUp()
            }
        }
        if !toggle.waitForExistence(timeout: 1) || !toggle.isHittable {
            for _ in 0..<4 {
                if toggle.waitForExistence(timeout: 1) && toggle.isHittable { break }
                app.swipeDown()
            }
        }
        XCTAssertTrue(toggle.waitForExistence(timeout: 10), "Expected Offline mode toggle in Settings")
        let innerSwitch = toggle.switches.firstMatch
        if innerSwitch.waitForExistence(timeout: 2) && innerSwitch.isHittable {
            innerSwitch.tap()
        } else {
            toggle.tap()
        }
    }

    @MainActor
    func testChatCanvasToggleAndThreadSwitching() {
        let app = launchApp(offline: false, locale: "en")

        let canvasButton = app.buttons["chat.canvasButton"]
        XCTAssertTrue(canvasButton.waitForExistence(timeout: 15), "Expected Canvas toggle button")
        canvasButton.tap()

        let canvasClose = app.buttons["canvas.closeButton"]
        XCTAssertTrue(canvasClose.waitForExistence(timeout: 10), "Expected Canvas sheet or side pane to open")
        canvasClose.tap()

        let canvasClosed = NSPredicate(format: "exists == false")
        expectation(for: canvasClosed, evaluatedWith: canvasClose)
        waitForExpectations(timeout: 10)

        // Switch chat thread via drawer on iPhone or sidebar on iPad.
        let secondChat = app.buttons["chat.thread.c2"]
        if !secondChat.exists || !secondChat.isHittable {
            let drawerButton = app.buttons["chat.drawerButton"]
            let drawerReady = NSPredicate(format: "exists == true AND hittable == true")
            expectation(for: drawerReady, evaluatedWith: drawerButton)
            waitForExpectations(timeout: 10)
            drawerButton.tap()
        }
        XCTAssertTrue(secondChat.waitForExistence(timeout: 10), "Expected second seeded chat thread")
        secondChat.tap()

        XCTAssertTrue(
            app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "AWS Europe")).firstMatch
                .waitForExistence(timeout: 10),
            "Expected switched chat messages to render"
        )
    }

    @MainActor
    func testTodosOfflineCreateToggleReorderAndReconnectFlush() {
        let app = launchApp(offline: false, locale: "en")
        selectTab("todos", index: 1, in: app)

        // Create a task online.
        let addField = app.textFields["todos.addField"]
        XCTAssertTrue(addField.waitForExistence(timeout: 10))
        addField.tap()
        addField.typeText("Inspect flange seals")
        let addButton = app.buttons["todos.addButton"]
        if addButton.waitForExistence(timeout: 2) {
            addButton.tap()
        } else {
            addField.typeText("\n")
        }
        XCTAssertTrue(app.staticTexts["Inspect flange seals"].waitForExistence(timeout: 10))

        // Toggle done on first seeded todo and test reorder controls.
        let t1Checkbox = app.buttons["todo.checkbox.t1"]
        XCTAssertTrue(t1Checkbox.waitForExistence(timeout: 10))
        t1Checkbox.tap()

        let reorderToggle = app.buttons["todos.reorderToggle"]
        XCTAssertTrue(reorderToggle.waitForExistence(timeout: 10))
        reorderToggle.tap()
        let moveUpT2 = app.buttons["todo.moveUp.t2"]
        if moveUpT2.waitForExistence(timeout: 5) && moveUpT2.isEnabled {
            moveUpT2.tap()
        }
        reorderToggle.tap()

        // Enable Offline mode in Settings and verify banner appears.
        toggleOfflineMode(in: app)
        let offlineStatus = app.staticTexts["offline.banner.status"]
        XCTAssertTrue(offlineStatus.waitForExistence(timeout: 10), "Expected offline status banner")

        // Create and toggle a task offline, then verify pending count increments.
        selectTab("todos", index: 1, in: app)
        let offlineAddField = app.textFields["todos.addField"]
        XCTAssertTrue(offlineAddField.waitForExistence(timeout: 10))
        offlineAddField.tap()
        offlineAddField.typeText("Offline follow-up")
        if app.buttons["todos.addButton"].waitForExistence(timeout: 2) {
            app.buttons["todos.addButton"].tap()
        } else {
            offlineAddField.typeText("\n")
        }
        XCTAssertTrue(app.staticTexts["Offline follow-up"].waitForExistence(timeout: 10))
        let t2Checkbox = app.buttons["todo.checkbox.t2"]
        XCTAssertTrue(t2Checkbox.waitForExistence(timeout: 10))
        t2Checkbox.tap()

        let pendingExpectation = NSPredicate(format: "label CONTAINS '2' OR label CONTAINS 'pending'")
        expectation(for: pendingExpectation, evaluatedWith: offlineStatus)
        waitForExpectations(timeout: 10)

        // Reconnect in Settings and verify outbox flushes to 0 pending (banner disappears).
        toggleOfflineMode(in: app)
        let statusCleared = NSPredicate(format: "exists == false")
        expectation(for: statusCleared, evaluatedWith: offlineStatus)
        waitForExpectations(timeout: 10)
    }

    @MainActor
    func testNotesOfflineEditShowsPendingSyncIndicator() {
        let app = launchApp(offline: true, locale: "en")
        selectTab("notes", index: 3, in: app)

        let noteRow = app.buttons["note.row.Helios-9 Maintenance Log"]
        let noteText = app.staticTexts["Helios-9 Maintenance Log"]
        let noteCell: XCUIElement
        if noteRow.waitForExistence(timeout: 10) {
            noteCell = noteRow
        } else {
            XCTAssertTrue(noteText.waitForExistence(timeout: 10))
            noteCell = noteText
        }
        noteCell.tap()

        let editButton = app.buttons["note.editButton"]
        XCTAssertTrue(editButton.waitForExistence(timeout: 10))
        editButton.tap()

        let editor = app.textViews["note.editor"]
        XCTAssertTrue(editor.waitForExistence(timeout: 10))
        editor.tap()
        editor.typeText("\n- Checked torque offline")

        editButton.tap()

        let pendingBadge = app.staticTexts["note.pendingSyncBadge"]
        XCTAssertTrue(pendingBadge.waitForExistence(timeout: 10), "Expected pending sync badge after offline note edit")
    }

    @MainActor
    func testDocumentsAndChatOfflineTransparency() {
        let app = launchApp(offline: true, locale: "en")

        let chatHostNotice = app.otherElements["chat.hostOnlyBanner"]
        let chatHostText = app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "LAN or VPN")).firstMatch
        XCTAssertTrue(
            chatHostNotice.waitForExistence(timeout: 15) || chatHostText.waitForExistence(timeout: 5),
            "Expected transparent host-only notice in offline Chat"
        )
        let sendButton = app.buttons["chat.sendButton"]
        XCTAssertTrue(sendButton.waitForExistence(timeout: 10))
        XCTAssertFalse(sendButton.isEnabled, "Send button must be disabled while offline")

        selectTab("docs", index: 2, in: app)
        let docsNotice = app.otherElements["docs.offlineNotice"]
        let docsNoticeText = app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "LAN or VPN")).firstMatch
        XCTAssertTrue(
            docsNotice.waitForExistence(timeout: 10) || docsNoticeText.waitForExistence(timeout: 5),
            "Expected offline transparency notice on Documents screen"
        )
        XCTAssertTrue(
            app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "Sonnenberg")).firstMatch
                .waitForExistence(timeout: 10),
            "Cached documents must stay readable offline"
        )
    }

    @MainActor
    func testSettingsLiveLanguageSwitchEnToDe() {
        let app = launchApp(offline: false, locale: "en")
        selectTab("settings", index: 4, in: app)

        let germanButton = app.buttons["settings.language.de"]
        XCTAssertTrue(germanButton.waitForExistence(timeout: 10), "Expected Deutsch language option")
        germanButton.tap()

        XCTAssertTrue(
            app.staticTexts["Einstellungen"].waitForExistence(timeout: 10),
            "Expected German Settings heading immediately after switching language"
        )
        XCTAssertTrue(
            app.staticTexts["Offline-Modus"].waitForExistence(timeout: 10),
            "Expected German Offline-Modus label immediately"
        )
        let todosTabGerman = app.buttons["Aufgaben"].waitForExistence(timeout: 10)
            || app.tabBars.buttons["Aufgaben"].waitForExistence(timeout: 10)
        XCTAssertTrue(todosTabGerman, "Expected German navigation tab label Aufgaben")
    }
}

// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import SwiftUI
import TonaCore

public enum AppTab: String, CaseIterable, Identifiable, Hashable {
    case chat
    case todos
    case docs
    case notes
    case settings

    public var id: String { rawValue }
}

@MainActor
public final class AppState: ObservableObject {
    @Published public var selectedTab: AppTab = .chat
    @Published public var showOnboarding: Bool = true
    @Published public var isDemoMode: Bool = false
    @Published public var language: AppLanguage {
        didSet { UserDefaults.standard.set(language.rawValue, forKey: Keys.language) }
    }
    @Published public var appearance: AppAppearance {
        didSet { UserDefaults.standard.set(appearance.rawValue, forKey: Keys.appearance) }
    }
    @Published public var requireBiometrics: Bool {
        didSet { UserDefaults.standard.set(requireBiometrics, forKey: Keys.biometrics) }
    }
    @Published public var toastMessage: String?
    @Published public var pairingError: String?
    @Published public var isPairing: Bool = false

    @Published public var pendingDocumentID: String?
    @Published public var pendingNotePath: String?

    public let chatVM: ChatViewModel
    public let workspaceVM: WorkspaceViewModel
    public let lockManager = BiometricLockManager()
    public let bonjour = BonjourBrowser()

    private let sessionStore: SessionStoreProtocol
    private var client: TonaClientProtocol
    private var toastTask: Task<Void, Never>?

    private enum Keys {
        static let language = "tona.mobile.language"
        static let appearance = "tona.mobile.appearance"
        static let biometrics = "tona.mobile.biometrics"
    }

    public init(sessionStore: SessionStoreProtocol = KeychainSessionStore()) {
        self.sessionStore = sessionStore
        let savedLang = UserDefaults.standard.string(forKey: Keys.language).flatMap(AppLanguage.init) ?? .en
        let savedAppearance = UserDefaults.standard.string(forKey: Keys.appearance).flatMap(AppAppearance.init) ?? .system
        self.language = savedLang
        self.appearance = savedAppearance
        self.requireBiometrics = UserDefaults.standard.bool(forKey: Keys.biometrics)

        if let existing = sessionStore.load() {
            let httpClient = TonaHTTPClient(pairedSession: existing)
            self.client = httpClient
            self.showOnboarding = false
            self.isDemoMode = false
        } else {
            self.client = OfflineDemoClient()
            self.showOnboarding = true
            self.isDemoMode = true
        }

        self.chatVM = ChatViewModel(client: self.client)
        self.workspaceVM = WorkspaceViewModel(client: self.client)
    }

    public var currentClient: TonaClientProtocol { client }
    public var serverEndpoint: ServerEndpoint { client.serverEndpoint }

    public var preferredColorScheme: ColorScheme? {
        switch appearance {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }

    public func t(_ key: String) -> String {
        TonaStrings.text(key, language: language)
    }

    public func tf(_ key: String, count: Int) -> String {
        TonaStrings.format(key, count: count, language: language)
    }

    public func bootstrap() async {
        guard !showOnboarding else { return }
        if !isDemoMode {
            let ok = (try? await client.verifySession()) ?? false
            if !ok {
                showOnboarding = true
                return
            }
        }
        await refreshAll()
    }

    public func refreshAll() async {
        await chatVM.loadInitial()
        await workspaceVM.loadAll()
    }

    public func enterOfflineDemo() async {
        let demo = OfflineDemoClient()
        switchClient(to: demo, isDemo: true)
        showOnboarding = false
        selectedTab = .chat
        await refreshAll()
    }

    public func pair(rawURL: String, serverName: String? = nil) async {
        isPairing = true
        pairingError = nil
        defer { isPairing = false }

        do {
            let parsed = try PairingURLParser.parse(rawURL)
            let session: PairedSession
            if parsed.token != nil {
                session = try await TonaHTTPClient.pair(link: parsed, serverName: serverName)
            } else {
                session = PairedSession(
                    serverName: serverName ?? (parsed.baseURL.host ?? "Tona Server"),
                    baseURL: parsed.baseURL,
                    cookieHeader: "",
                    transport: parsed.transport
                )
            }
            try sessionStore.save(session)
            let httpClient = TonaHTTPClient(pairedSession: session)
            switchClient(to: httpClient, isDemo: false)
            showOnboarding = false
            selectedTab = .chat
            showToast("Paired with \(session.serverName) \u{00B7} \(serverEndpoint.hostDisplay)")
            await refreshAll()
        } catch {
            pairingError = error.localizedDescription
        }
    }

    public func signOut(revokeAll: Bool) async {
        if !isDemoMode {
            if revokeAll {
                _ = try? await client.revokeAllSessions()
            } else {
                try? await client.signOut()
            }
        }
        try? sessionStore.clear()
        let demo = OfflineDemoClient()
        switchClient(to: demo, isDemo: true)
        showOnboarding = true
        showToast(revokeAll ? "Revoked all sessions" : "Signed out")
    }

    public func openDocument(id: String) {
        pendingDocumentID = id
        selectedTab = .docs
    }

    public func openNote(path: String) {
        pendingNotePath = path
        selectedTab = .notes
    }

    public func openChat(id: String) {
        selectedTab = .chat
        Task { await chatVM.selectChat(id: id) }
    }

    public func askInChat(prompt: String) {
        selectedTab = .chat
        Task { await chatVM.sendMessage(prompt) }
    }

    public func showToast(_ message: String) {
        toastTask?.cancel()
        toastMessage = message
        toastTask = Task {
            try? await Task.sleep(nanoseconds: 2_800_000_000)
            if !Task.isCancelled {
                toastMessage = nil
            }
        }
    }

    private func switchClient(to newClient: TonaClientProtocol, isDemo: Bool) {
        self.client = newClient
        self.isDemoMode = isDemo
        chatVM.replaceClient(newClient)
        workspaceVM.replaceClient(newClient)
    }
}

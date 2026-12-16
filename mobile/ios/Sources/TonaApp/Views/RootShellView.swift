// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct RootShellView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var chatVM: ChatViewModel
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.colorScheme) private var scheme
    @Environment(\.scenePhase) private var scenePhase

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        let showPrivacyCurtain = !appState.lockManager.isLocked && AppLockPolicy.shouldShowPrivacyCurtain(
            scenePhaseIsActive: scenePhase == .active,
            hasActivePairedSession: appState.hasActivePairedSession,
            requireBiometrics: appState.requireBiometrics,
            isUITesting: appState.isUITesting
        )
        ZStack {
            if appState.lockManager.isLocked {
                biometricLockOverlay(palette: palette)
            } else {
                unlockedShell(palette: palette)
                    .accessibilityHidden(showPrivacyCurtain)
            }
            if showPrivacyCurtain {
                TonaPrivacyCurtainView()
                    .zIndex(999)
            }
        }
        .background(palette.sheet.ignoresSafeArea())
        .task(id: scenePhase) {
            guard scenePhase == .active && appState.lockManager.isLocked else { return }
            await appState.unlockBiometrics()
        }
        .alert(
            appState.t("pairing.confirmTitle"),
            isPresented: Binding(
                get: { scenePhase == .active && !appState.lockManager.isLocked && appState.pendingPairingRequest != nil },
                set: { if !$0 { appState.cancelPendingPairing() } }
            ),
            presenting: appState.pendingPairingRequest
        ) { request in
            Button(appState.t("common.cancel"), role: .cancel) {
                appState.cancelPendingPairing()
            }
            Button(appState.t("pairing.confirmAction")) {
                appState.cancelPendingPairing()
                Task { await appState.confirmPendingPairing(request) }
            }
        } message: { request in
            if let existing = request.replacesExistingHost, !existing.isEmpty {
                Text(appState.t("pairing.confirmReplaceMessage", args: [
                    "host": request.targetHost,
                    "scheme": request.targetScheme,
                    "existing": existing,
                ]))
            } else {
                Text(appState.t("pairing.confirmMessage", args: [
                    "host": request.targetHost,
                    "scheme": request.targetScheme,
                ]))
            }
        }
        .alert(
            appState.t("pairing.pendingLossTitle"),
            isPresented: Binding(
                get: { scenePhase == .active && !appState.lockManager.isLocked && appState.pendingLossPairing != nil },
                set: { if !$0 { appState.cancelPendingLossPairing() } }
            ),
            presenting: appState.pendingLossPairing
        ) { staged in
            Button(appState.t("common.cancel"), role: .cancel) {
                appState.cancelPendingLossPairing()
            }
            Button(appState.t("pairing.pendingLossAction"), role: .destructive) {
                Task { await appState.confirmPendingLossPairing(staged) }
            }
        } message: { staged in
            Text(appState.pendingLossMessage(staged))
        }
    }

    private func unlockedShell(palette: TonaPalette) -> some View {
        ZStack {
            if appState.showOnboarding {
                OnboardingView()
            } else if sizeClass == .regular {
                ipadSplitShell(palette: palette)
                    .id(appState.sessionID)
            } else {
                iphoneTabShell(palette: palette)
                    .id(appState.sessionID)
            }

            if let toast = appState.toastMessage {
                VStack {
                    Spacer()
                    TonaToastView(message: toast)
                        .padding(.bottom, sizeClass == .compact ? 72 : 24)
                }
                .transition(.move(edge: .bottom).combined(with: .opacity))
                .animation(.easeInOut(duration: 0.16), value: appState.toastMessage)
            }
        }
    }

    private func iphoneTabShell(palette: TonaPalette) -> some View {
        VStack(spacing: 0) {
            topStatusBanners(topPadding: 4)

            TabView(selection: $appState.selectedTab) {
                ChatView(isSplitLayout: false)
                    .tabItem {
                        Label(appState.t("tab.chat"), systemImage: "bubble.left")
                            .accessibilityIdentifier("tab.chat")
                    }
                    .tag(AppTab.chat)

                TodosView()
                    .tabItem {
                        Label(appState.t("tab.todos"), systemImage: "checkmark.square")
                            .accessibilityIdentifier("tab.todos")
                    }
                    .tag(AppTab.todos)

                DocumentsView()
                    .tabItem {
                        Label(appState.t("tab.docs"), systemImage: "folder")
                            .accessibilityIdentifier("tab.docs")
                    }
                    .tag(AppTab.docs)

                NotesSearchView()
                    .tabItem {
                        Label(appState.t("tab.notes"), systemImage: "doc.text")
                            .accessibilityIdentifier("tab.notes")
                    }
                    .tag(AppTab.notes)

                SettingsView()
                    .tabItem {
                        Label(appState.t("tab.settings"), systemImage: "gearshape")
                            .accessibilityIdentifier("tab.settings")
                    }
                    .tag(AppTab.settings)
            }
            .tint(palette.accent)
        }
    }

    private func ipadSplitShell(palette: TonaPalette) -> some View {
        NavigationSplitView {
            List {
                Section {
                    Button {
                        chatVM.startNewChat()
                        appState.selectedTab = .chat
                    } label: {
                        Label(appState.t("chat.newChat"), systemImage: "plus")
                            .foregroundStyle(palette.accent)
                            .fontWeight(.medium)
                    }
                    .accessibilityIdentifier("chat.newChatButton")

                    sidebarRow(tab: .chat, title: appState.t("tab.chat"), icon: "bubble.left", palette: palette)
                    sidebarRow(tab: .todos, title: appState.t("tab.todos"), icon: "checkmark.square", palette: palette)
                    sidebarRow(tab: .docs, title: appState.t("tab.docs"), icon: "folder", palette: palette)
                    sidebarRow(tab: .notes, title: appState.t("tab.notes"), icon: "doc.text", palette: palette)
                    sidebarRow(tab: .settings, title: appState.t("tab.settings"), icon: "gearshape", palette: palette)
                }

                if !chatVM.chats.isEmpty {
                    Section(appState.t("chat.title")) {
                        ForEach(chatVM.chats) { chat in
                            Button {
                                appState.openChat(id: chat.id)
                            } label: {
                                let isCurrent = appState.selectedTab == .chat && chatVM.activeChat?.id == chat.id
                                let displayTitle = chat.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                    ? appState.t("chat.newChat")
                                    : chat.title
                                Text(displayTitle)
                                    .lineLimit(1)
                                    .font(TonaFont.subheadline(weight: isCurrent ? .semibold : .regular))
                                    .foregroundStyle(isCurrent ? palette.accent : palette.inkBody)
                            }
                            .accessibilityIdentifier("chat.thread.\(chat.id)")
                        }
                    }
                }
            }
            .listStyle(.sidebar)
            .navigationTitle("tona")
            .toolbar {
                ToolbarItem(placement: .principal) {
                    TonaMarkView(height: 20, showWordmark: true)
                }
            }
        } detail: {
            VStack(spacing: 0) {
                topStatusBanners(topPadding: 8)

                switch appState.selectedTab {
                case .chat: ChatView(isSplitLayout: true)
                case .todos: TodosView()
                case .docs: DocumentsView()
                case .notes: NotesSearchView()
                case .settings: SettingsView()
                }
            }
            .background(palette.sheet)
        }
        .tint(palette.accent)
    }

    @ViewBuilder
    private func topStatusBanners(topPadding: CGFloat) -> some View {
        if appState.isDemoMode && !appState.isManualOffline {
            DemoModeBanner(
                message: appState.t("demo.banner"),
                actionTitle: appState.t("demo.connectServer"),
                onConnect: { appState.showOnboarding = true }
            )
        } else if OfflineStatusBanner.shouldDisplay(snapshot: appState.syncSnapshot) {
            OfflineStatusBanner(snapshot: appState.syncSnapshot) {
                Task { await appState.syncNow() }
            }
            .padding(.top, topPadding)
        }

        if !appState.isDemoMode && !appState.isUITesting && appState.compatibilityStatus != .compatible {
            let allowDismiss: Bool = {
                if case .appUpdateRequired = appState.compatibilityStatus { return false }
                return true
            }()
            if !allowDismiss || !appState.compatibilityBannerDismissed {
                CompatibilityStatusBanner(
                    status: appState.compatibilityStatus,
                    onDismiss: allowDismiss ? { appState.dismissCompatibilityBanner() } : nil
                )
            }
        }
    }

    private func sidebarRow(tab: AppTab, title: String, icon: String, palette: TonaPalette) -> some View {
        Button {
            appState.selectedTab = tab
        } label: {
            let active = appState.selectedTab == tab
            Label(title, systemImage: icon)
                .font(TonaFont.subheadline(weight: active ? .semibold : .regular))
                .foregroundStyle(active ? palette.accent : palette.ink)
        }
        .accessibilityIdentifier("tab.\(tab.rawValue)")
    }

    private func biometricLockOverlay(palette: TonaPalette) -> some View {
        VStack(spacing: 20) {
            TonaAppIconTile(size: 64)
            Text(appState.t("lock.title"))
                .font(TonaFont.title3())
                .foregroundStyle(palette.ink)
            Button(appState.biometricUnlockLabel) {
                Task {
                    await appState.unlockBiometrics()
                }
            }
            .buttonStyle(TonaPrimaryButtonStyle())
            .disabled(appState.lockManager.isAuthenticating)
            .accessibilityIdentifier("lock.unlockButton")
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.sheet.ignoresSafeArea())
    }
}

public struct TonaPrivacyCurtainView: View {
    @Environment(\.colorScheme) private var scheme

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(spacing: 16) {
            TonaAppIconTile(size: 64)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.sheet.ignoresSafeArea())
        .accessibilityElement(children: .ignore)
        .accessibilityIdentifier("lock.privacyCurtain")
    }
}

public struct TonaPrivacyCurtainModifier: ViewModifier {
    @EnvironmentObject private var appState: AppState
    @Environment(\.scenePhase) private var scenePhase

    public init() {}

    public func body(content: Content) -> some View {
        let showCurtain = appState.lockManager.isLocked || AppLockPolicy.shouldShowPrivacyCurtain(
            scenePhaseIsActive: scenePhase == .active,
            hasActivePairedSession: appState.hasActivePairedSession,
            requireBiometrics: appState.requireBiometrics,
            isUITesting: appState.isUITesting
        )
        ZStack {
            content
                .accessibilityHidden(showCurtain)
            if showCurtain {
                TonaPrivacyCurtainView()
                    .zIndex(999)
            }
        }
    }
}

public extension View {
    /// Covers presented sheets and full-screen covers with an opaque curtain while inactive or locked.
    func tonaPrivacyCurtain() -> some View {
        modifier(TonaPrivacyCurtainModifier())
    }
}

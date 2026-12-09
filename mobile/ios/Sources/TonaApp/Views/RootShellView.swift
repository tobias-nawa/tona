// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct RootShellView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var chatVM: ChatViewModel
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.colorScheme) private var scheme

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        ZStack {
            if appState.showOnboarding {
                OnboardingView()
            } else if sizeClass == .regular {
                ipadSplitShell(palette: palette)
            } else {
                iphoneTabShell(palette: palette)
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

            if appState.lockManager.isLocked {
                biometricLockOverlay(palette: palette)
            }
        }
        .background(palette.sheet.ignoresSafeArea())
    }

    private func iphoneTabShell(palette: TonaPalette) -> some View {
        VStack(spacing: 0) {
            if appState.isDemoMode {
                DemoModeBanner(
                    message: appState.t("demo.banner"),
                    actionTitle: appState.t("demo.connectServer"),
                    onConnect: { appState.showOnboarding = true }
                )
                .padding(.top, 4)
            }

            TabView(selection: $appState.selectedTab) {
                ChatView(isSplitLayout: false)
                    .tabItem { Label(appState.t("tab.chat"), systemImage: "bubble.left") }
                    .tag(AppTab.chat)

                TodosView()
                    .tabItem { Label(appState.t("tab.todos"), systemImage: "checkmark.square") }
                    .tag(AppTab.todos)

                DocumentsView()
                    .tabItem { Label(appState.t("tab.docs"), systemImage: "folder") }
                    .tag(AppTab.docs)

                NotesSearchView()
                    .tabItem { Label(appState.t("tab.notes"), systemImage: "doc.text") }
                    .tag(AppTab.notes)

                SettingsView()
                    .tabItem { Label(appState.t("tab.settings"), systemImage: "gearshape") }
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
                                Text(chat.title)
                                    .lineLimit(1)
                                    .font(.system(size: 14, weight: isCurrent ? .semibold : .regular))
                                    .foregroundStyle(isCurrent ? palette.accent : palette.inkBody)
                            }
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
                if appState.isDemoMode {
                    DemoModeBanner(
                        message: appState.t("demo.banner"),
                        actionTitle: appState.t("demo.connectServer"),
                        onConnect: { appState.showOnboarding = true }
                    )
                    .padding(.top, 8)
                }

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

    private func sidebarRow(tab: AppTab, title: String, icon: String, palette: TonaPalette) -> some View {
        Button {
            appState.selectedTab = tab
        } label: {
            let active = appState.selectedTab == tab
            Label(title, systemImage: icon)
                .font(.system(size: 14, weight: active ? .semibold : .regular))
                .foregroundStyle(active ? palette.accent : palette.ink)
        }
    }

    private func biometricLockOverlay(palette: TonaPalette) -> some View {
        VStack(spacing: 20) {
            TonaAppIconTile(size: 64)
            Text(appState.t("lock.title"))
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(palette.ink)
            Button(appState.t("lock.unlock")) {
                Task {
                    _ = await appState.lockManager.unlock(reason: appState.t("lock.unlock"))
                }
            }
            .buttonStyle(TonaPrimaryButtonStyle())
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.sheet.ignoresSafeArea())
        .task {
            _ = await appState.lockManager.unlock(reason: appState.t("lock.unlock"))
        }
    }
}

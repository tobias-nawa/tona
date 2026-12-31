// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Combine
import Foundation
import TonaCore

public enum AppTab: String, CaseIterable, Identifiable, Hashable, Sendable {
    case chat
    case todos
    case docs
    case notes
    case settings

    public var id: String { rawValue }
}

@MainActor
public final class NavigationRouter: ObservableObject {
    @Published public var selectedTab: AppTab = .chat
    @Published public var pendingDocumentID: String?
    @Published public var pendingNotePath: String?
    @Published public var pendingTodoID: String?
    @Published public var toastMessage: String?

    private var toastTask: Task<Void, Never>?

    public init() {}

    public func resetToChat() {
        pendingDocumentID = nil
        pendingNotePath = nil
        pendingTodoID = nil
        selectedTab = .chat
    }

    public func openTodo(id: String) {
        pendingTodoID = id
        selectedTab = .todos
    }

    public func openDocument(id: String) {
        pendingDocumentID = id
        selectedTab = .docs
    }

    public func openNote(path: String) {
        pendingNotePath = NotePage.stripLineFragment(path)
        selectedTab = .notes
    }

    public func openChat(id: String, isOnline: Bool, chatVM: ChatViewModel) {
        selectedTab = .chat
        Task { await chatVM.selectChat(id: id, isOnline: isOnline) }
    }

    public func askInChat(
        prompt: String,
        isHostReachable: Bool,
        offlineNotice: String,
        chatVM: ChatViewModel
    ) {
        guard isHostReachable else {
            showToast(offlineNotice)
            return
        }
        selectedTab = .chat
        Task { await chatVM.sendMessage(prompt, isOnline: true) }
    }

    public func showToast(_ message: String) {
        toastTask?.cancel()
        toastMessage = message
        toastTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 2_800_000_000)
            guard let self, !Task.isCancelled else { return }
            self.toastMessage = nil
        }
    }
}

extension AppState {
    public var pendingTodoID: String? {
        get { navigation.pendingTodoID }
        set { navigation.pendingTodoID = newValue }
    }

    public func openTodo(id: String) {
        navigation.openTodo(id: id)
    }
}

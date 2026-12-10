// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore

@MainActor
public final class ChatViewModel: ObservableObject {
    @Published public var chats: [ChatMeta] = []
    @Published public var activeChat: ChatDetail?
    @Published public var widgets: [CanvasWidget] = []
    @Published public var models: [ModelInfo] = []
    @Published public var activeModelName: String = "Ornith 1.5 35B"

    @Published public var isStreaming: Bool = false
    @Published public var streamingText: String = ""
    @Published public var errorMessage: String?

    @Published public var isDrawerOpen: Bool = false
    @Published public var isCanvasOpen: Bool = false
    @Published public var drawerSearch: String = ""

    private var client: TonaClientProtocol
    private let offlineStore: OfflineWorkspaceStore
    private var streamTask: Task<Void, Never>?

    public init(client: TonaClientProtocol, offlineStore: OfflineWorkspaceStore) {
        self.client = client
        self.offlineStore = offlineStore
    }

    public func replaceClient(_ newClient: TonaClientProtocol) {
        streamTask?.cancel()
        self.client = newClient
        self.chats = []
        self.activeChat = nil
        self.widgets = []
        self.isStreaming = false
        self.streamingText = ""
    }

    public func loadInitial(isOnline: Bool = true) async {
        if isOnline {
            do {
                async let loadedModels = client.listModels()
                async let loadedChats = client.listChats()
                let (modelList, chatList) = try await (loadedModels, loadedChats)
                models = modelList
                if let loaded = modelList.first(where: \.isLoaded) ?? modelList.first {
                    activeModelName = loaded.name
                }
                chats = chatList
                try? await offlineStore.cacheRemoteSnapshot(chats: chatList)
                if let first = chatList.first {
                    await selectChat(id: first.id, isOnline: true)
                } else {
                    activeChat = nil
                    widgets = []
                }
                return
            } catch {
                // Fall back seamlessly to cached chat history when host is unreachable.
            }
        }

        let cachedChats = await offlineStore.cachedChats()
        chats = cachedChats
        if let first = cachedChats.first {
            await selectChat(id: first.id, isOnline: false)
        }
    }

    public func selectChat(id: String, isOnline: Bool = true) async {
        streamTask?.cancel()
        isStreaming = false
        streamingText = ""
        if isOnline {
            do {
                async let detail = client.getChat(id: id)
                async let canvas = client.listCanvasWidgets(chatID: id)
                let (chat, canvasWidgets) = try await (detail, canvas)
                activeChat = chat
                widgets = canvasWidgets
                isDrawerOpen = false
                try? await offlineStore.cacheChatDetail(chat, widgets: canvasWidgets)
                return
            } catch {
                // Fall back to cached chat detail below.
            }
        }

        activeChat = await offlineStore.cachedChatDetail(id: id)
        widgets = await offlineStore.cachedCanvasWidgets(chatID: id)
        isDrawerOpen = false
    }

    public func startNewChat() {
        streamTask?.cancel()
        isStreaming = false
        streamingText = ""
        activeChat = nil
        widgets = []
        isDrawerOpen = false
        isCanvasOpen = false
    }

    public func selectModel(_ model: ModelInfo, isOnline: Bool) async {
        guard isOnline else { return }
        activeModelName = model.name
        do {
            try await client.useModel(id: model.id)
            models = try await client.listModels()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func sendMessage(_ rawText: String, attachments: [ChatAttachment] = [], isOnline: Bool = true) async {
        guard isOnline else { return }
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !attachments.isEmpty else { return }

        errorMessage = nil
        do {
            var current: ChatDetail
            if let existing = activeChat {
                current = existing
            } else {
                let title = trimmed.count > 40 ? String(trimmed.prefix(39)) + "\u{2026}" : trimmed
                current = try await client.createChat(title: title)
                chats.insert(current.meta, at: 0)
            }

            let optimisticUser = ChatMessage(role: "user", content: trimmed, attachments: attachments.isEmpty ? nil : attachments)
            current.messages.append(optimisticUser)
            activeChat = current

            isStreaming = true
            streamingText = ""

            let stream = client.streamMessage(chatID: current.id, content: trimmed, attachments: attachments)
            for try await event in stream {
                handleStreamEvent(event, chatID: current.id)
            }

            if let updated = try? await client.getChat(id: current.id) {
                activeChat = updated
                if let updatedWidgets = try? await client.listCanvasWidgets(chatID: current.id) {
                    widgets = updatedWidgets
                    try? await offlineStore.cacheChatDetail(updated, widgets: updatedWidgets)
                } else {
                    try? await offlineStore.cacheChatDetail(updated)
                }
            }
            if let refreshedChats = try? await client.listChats() {
                chats = refreshedChats
                try? await offlineStore.cacheRemoteSnapshot(chats: refreshedChats)
            }
            isStreaming = false
            streamingText = ""
        } catch {
            isStreaming = false
            streamingText = ""
            errorMessage = error.localizedDescription
        }
    }

    public func evaluateCalculator(widgetID: String, expression: String, isOnline: Bool) async {
        guard let chatID = activeChat?.id,
              let idx = widgets.firstIndex(where: { $0.id == widgetID }),
              let result = FormulaEvaluator.evaluate(expression) else {
            return
        }
        var widget = widgets[idx]
        var history = widget.content.history ?? []
        let entry = CalcEntry(expression: expression, result: result)
        if history.first != entry {
            history.insert(entry, at: 0)
            if history.count > 8 { history.removeLast() }
        }
        widget.content.expression = expression
        widget.content.result = result
        widget.content.history = history
        widgets[idx] = widget

        guard isOnline else { return }
        let updateReq = CalculatorUpdateRequest(
            chatID: chatID,
            widgetID: widgetID,
            title: widget.title,
            expression: expression,
            result: result,
            history: history
        ).withRevision(widget.rev)
        if let saved = try? await client.updateCalculatorWidget(updateReq) {
            widgets[idx] = saved
        }
    }

    public func transcribeWAV(_ data: Data, language: AppLanguage) async throws -> String {
        let transcript = try await client.transcribeAudio(
            wavData: data,
            filename: "dictation.wav",
            language: language.rawValue
        )
        return transcript.text
    }

    public var filteredChats: [ChatMeta] {
        let q = drawerSearch.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return chats }
        return chats.filter { $0.title.lowercased().contains(q) }
    }

    private func handleStreamEvent(_ event: ChatStreamEvent, chatID: String) {
        switch event {
        case let .start(meta):
            if let idx = chats.firstIndex(where: { $0.id == meta.id }) {
                chats[idx] = meta
            }
        case let .delta(text, _):
            streamingText += text
        case let .done(message):
            if activeChat?.id == chatID {
                activeChat?.messages.append(message)
            }
            streamingText = ""
        case let .contextTooLong(message, _):
            errorMessage = message
        case let .error(_, message):
            errorMessage = message
        }
    }
}

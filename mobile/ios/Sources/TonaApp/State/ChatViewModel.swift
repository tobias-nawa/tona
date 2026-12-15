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
    @Published public var errorMessage: String?

    @Published public var isDrawerOpen: Bool = false
    @Published public var isCanvasOpen: Bool = false
    @Published public var drawerSearch: String = ""

    public let streamBuffer = ChatStreamBuffer()

    private var client: TonaClientProtocol
    private let offlineStore: OfflineWorkspaceStore
    private var streamTask: Task<Void, Never>?
    private var selectionGeneration: UInt64 = 0
    private var onChatEvicted: (@MainActor (String) -> Void)?

    public init(client: TonaClientProtocol, offlineStore: OfflineWorkspaceStore) {
        self.client = client
        self.offlineStore = offlineStore
    }

    public func setOnChatEvicted(_ handler: (@MainActor (String) -> Void)?) {
        onChatEvicted = handler
    }

    public func invalidateSession() {
        cancelActiveStream()
        selectionGeneration &+= 1
        self.chats = []
        self.activeChat = nil
        self.widgets = []
        self.models = []
        self.drawerSearch = ""
        self.errorMessage = nil
        self.isDrawerOpen = false
        self.isCanvasOpen = false
    }

    public func replaceClient(_ newClient: TonaClientProtocol) {
        self.client = newClient
        invalidateSession()
    }

    public func loadInitial(isOnline: Bool = true, useSyncedChatList: Bool = false) async {
        let gen = selectionGeneration
        let storeGen = await offlineStore.storeGeneration
        guard selectionGeneration == gen else { return }
        if isOnline {
            do {
                if useSyncedChatList {
                    let modelList = try await client.listModels()
                    guard selectionGeneration == gen else { return }
                    applyModels(modelList)
                    let syncedChats = await offlineStore.cachedChats()
                    guard selectionGeneration == gen else { return }
                    applyChatList(syncedChats)
                    await reconcileActiveChat(against: syncedChats, isOnline: true)
                    return
                }
                async let loadedModels = client.listModels()
                async let loadedChats = client.listChats()
                let (modelList, rawChats) = try await (loadedModels, loadedChats)
                guard selectionGeneration == gen else { return }
                applyModels(modelList)
                let chatList = await ChatFallbackHydrator.loadVerifiedSharedChats(
                    from: rawChats, client: client, store: offlineStore, expectedStoreGeneration: storeGen,
                    shouldCommit: { [weak self] in await self?.isCurrentSelection(gen) ?? false }
                )
                guard selectionGeneration == gen else { return }
                applyChatList(chatList)
                await reconcileActiveChat(against: chatList, isOnline: true)
                return
            } catch {
                guard selectionGeneration == gen else { return }
                // Fall back seamlessly to cached chat history when host is unreachable.
            }
        }

        let cachedChats = await offlineStore.cachedChats()
        guard selectionGeneration == gen else { return }
        applyChatList(cachedChats)
        await reconcileActiveChat(against: cachedChats, isOnline: false)
    }

    public func reloadCachedChatList() async {
        await reloadCachedChatList(isOnline: false)
    }

    public func reloadCachedChatList(isOnline: Bool) async {
        let gen = selectionGeneration
        let cachedChats = await offlineStore.cachedChats()
        guard selectionGeneration == gen else { return }
        applyChatList(cachedChats)
        guard !isStreaming, let activeID = activeChat?.id else { return }
        let hasCachedDetail = await offlineStore.cachedChatDetail(id: activeID) != nil
        guard selectionGeneration == gen, !isStreaming, activeChat?.id == activeID else { return }
        if ChatSelectionPolicy.shouldEvictActiveChatAfterSync(
            activeChatID: activeID, cachedChats: cachedChats,
            hasCachedDetail: hasCachedDetail, isStreaming: isStreaming
        ) {
            clearEvictedActiveChat()
            onChatEvicted?(activeID)
            return
        }
        guard ChatSelectionPolicy.shouldRefreshInvalidatedActiveChatAfterSync(
            activeChatID: activeID, cachedChats: cachedChats,
            hasCachedDetail: hasCachedDetail, isStreaming: isStreaming
        ) else { return }
        await refreshInvalidatedActiveChat(id: activeID, isOnline: isOnline, generation: gen)
    }

    private func refreshInvalidatedActiveChat(id: String, isOnline: Bool, generation: UInt64) async {
        guard isOnline else {
            clearEvictedActiveChat()
            return
        }
        let storeGen = await offlineStore.storeGeneration
        guard selectionGeneration == generation, !isStreaming, activeChat?.id == id else { return }
        do {
            let rawChat = try await client.getChat(id: id)
            guard selectionGeneration == generation, !isStreaming, activeChat?.id == id else { return }
            if rawChat.isLocalScope {
                try? await offlineStore.evictChat(id: id, expectedStoreGeneration: storeGen)
                chats.removeAll { $0.id == id }
                clearEvictedActiveChat()
                onChatEvicted?(id)
                return
            }
            let chat = rawChat.filteringLocalScope()
            let remoteWidgets = (try? await client.listCanvasWidgets(chatID: id))?
                .filter { !$0.isLocalScope }
            guard selectionGeneration == generation, !isStreaming, activeChat?.id == id else { return }
            let resolvedWidgets = remoteWidgets ?? []
            activeChat = chat
            updateChatMeta(chat)
            widgets = resolvedWidgets
            if resolvedWidgets.isEmpty {
                isCanvasOpen = false
            }
            try? await offlineStore.cacheChatDetail(chat, widgets: remoteWidgets, expectedStoreGeneration: storeGen)
        } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
            guard selectionGeneration == generation, !isStreaming, activeChat?.id == id else { return }
            try? await offlineStore.evictChat(id: id, expectedStoreGeneration: storeGen)
            chats.removeAll { $0.id == id }
            clearEvictedActiveChat()
            onChatEvicted?(id)
        } catch {
            guard selectionGeneration == generation, !isStreaming, activeChat?.id == id else { return }
            clearEvictedActiveChat()
        }
    }

    private func isCurrentSelection(_ generation: UInt64) -> Bool { selectionGeneration == generation }

    private func updateChatMeta(_ chat: ChatDetail) {
        if let idx = chats.firstIndex(where: { $0.id == chat.id }) { chats[idx] = chat.meta }
    }

    private func applyModels(_ modelList: [ModelInfo]) {
        models = modelList
        if let loaded = modelList.first(where: \.isLoaded) ?? modelList.first {
            activeModelName = loaded.name
        }
    }

    private func applyChatList(_ chatList: [ChatMeta]) {
        if isStreaming, let active = activeChat, !chatList.contains(where: { $0.id == active.id }) {
            chats = [active.meta] + chatList
        } else {
            chats = chatList
        }
    }

    private func reconcileActiveChat(against chatList: [ChatMeta], isOnline: Bool) async {
        if isStreaming, activeChat != nil {
            return
        }
        let targetID = ChatSelectionPolicy.resolveActiveChatID(
            currentActiveID: activeChat?.id,
            refreshedChats: chatList,
            isStreaming: isStreaming
        )
        guard let targetID else {
            clearEvictedActiveChat()
            return
        }
        await selectChat(id: targetID, isOnline: isOnline)
    }

    private func clearEvictedActiveChat() {
        activeChat = nil
        widgets = []
        isCanvasOpen = false
    }

    public func selectChat(id: String, isOnline: Bool = true) async {
        cancelActiveStream()
        selectionGeneration &+= 1
        let generation = selectionGeneration
        let storeGen = await offlineStore.storeGeneration
        guard generation == selectionGeneration else { return }

        if isOnline {
            do {
                let rawChat = try await client.getChat(id: id)
                guard generation == selectionGeneration else { return }
                if rawChat.isLocalScope {
                    try? await offlineStore.evictChat(id: id, expectedStoreGeneration: storeGen)
                    chats.removeAll { $0.id == id }
                    clearEvictedActiveChat()
                    isDrawerOpen = false
                    onChatEvicted?(id)
                    return
                }
                let chat = rawChat.filteringLocalScope()
                let remoteWidgets = (try? await client.listCanvasWidgets(chatID: id))?
                    .filter { !$0.isLocalScope }
                guard generation == selectionGeneration else { return }
                let resolvedWidgets: [CanvasWidget]
                if let remoteWidgets {
                    resolvedWidgets = remoteWidgets
                } else {
                    resolvedWidgets = await offlineStore.cachedCanvasWidgets(chatID: id)
                    guard generation == selectionGeneration else { return }
                }
                activeChat = chat
                updateChatMeta(chat)
                widgets = resolvedWidgets
                isDrawerOpen = false
                try? await offlineStore.cacheChatDetail(chat, widgets: remoteWidgets, expectedStoreGeneration: storeGen)
                return
            } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
                guard generation == selectionGeneration else { return }
                try? await offlineStore.evictChat(id: id, expectedStoreGeneration: storeGen)
                chats.removeAll { $0.id == id }
                clearEvictedActiveChat()
                isDrawerOpen = false
                onChatEvicted?(id)
                return
            } catch {
                guard generation == selectionGeneration else { return }
                // Fall back to cached chat detail below on transient errors.
            }
        }

        let cachedDetail = await offlineStore.cachedChatDetail(id: id)
        let cachedWidgets = await offlineStore.cachedCanvasWidgets(chatID: id)
        guard generation == selectionGeneration else { return }
        activeChat = cachedDetail
        widgets = cachedWidgets
        isDrawerOpen = false
    }

    public func startNewChat() {
        cancelActiveStream()
        selectionGeneration &+= 1
        clearEvictedActiveChat()
        isDrawerOpen = false
    }

    public func selectModel(_ model: ModelInfo, isOnline: Bool) async {
        guard isOnline else { return }
        let gen = selectionGeneration
        activeModelName = model.name
        do {
            try await client.useModel(id: model.id)
            guard selectionGeneration == gen else { return }
            let loadedModels = try await client.listModels()
            guard selectionGeneration == gen else { return }
            models = loadedModels
        } catch {
            guard selectionGeneration == gen else { return }
            errorMessage = error.localizedDescription
        }
    }

    public func sendMessage(_ rawText: String, attachments: [ChatAttachment] = [], isOnline: Bool = true) async {
        guard isOnline else { return }
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !attachments.isEmpty else { return }

        cancelActiveStream()
        let generation = selectionGeneration
        let task: Task<Void, Never> = Task { @MainActor [weak self] in
            guard let self else { return }
            await self.runSendMessage(trimmed: trimmed, attachments: attachments, generation: generation)
        }
        streamTask = task
        await task.value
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
        let gen = selectionGeneration
        let updateReq = CalculatorUpdateRequest(
            chatID: chatID, widgetID: widgetID, title: widget.title,
            expression: expression, result: result, history: history
        ).withRevision(widget.rev)
        if let saved = try? await client.updateCalculatorWidget(updateReq),
           selectionGeneration == gen,
           activeChat?.id == chatID,
           let currentIdx = widgets.firstIndex(where: { $0.id == widgetID }) {
            widgets[currentIdx] = saved
        }
    }

    public func transcribeWAV(_ data: Data, language: AppLanguage) async throws -> String {
        let transcript = try await client.transcribeAudio(wavData: data, filename: "dictation.wav", language: language.rawValue)
        return transcript.text
    }

    public var filteredChats: [ChatMeta] {
        let q = drawerSearch.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return chats }
        return chats.filter { $0.title.lowercased().contains(q) }
    }

    private func cancelActiveStream() {
        streamTask?.cancel()
        streamTask = nil
        isStreaming = false
        streamBuffer.reset()
    }

    private func runSendMessage(trimmed: String, attachments: [ChatAttachment], generation: UInt64) async {
        errorMessage = nil
        let storeGen = await offlineStore.storeGeneration
        guard !Task.isCancelled, generation == selectionGeneration else { return }
        var targetChatID: String?
        do {
            var current: ChatDetail
            if let existing = activeChat {
                current = existing
            } else {
                let title = trimmed.count > 40 ? String(trimmed.prefix(39)) + "\u{2026}" : trimmed
                let created = try await client.createChat(title: title)
                guard !Task.isCancelled, generation == selectionGeneration, activeChat == nil else { return }
                current = created
                chats.insert(current.meta, at: 0)
            }
            targetChatID = current.id

            let optimisticUser = ChatMessage(
                role: "user",
                content: trimmed,
                attachments: attachments.isEmpty ? nil : attachments
            )
            current.messages.append(optimisticUser)
            activeChat = current

            isStreaming = true
            streamBuffer.reset()

            let stream = client.streamMessage(chatID: current.id, content: trimmed, attachments: attachments)
            for try await event in stream {
                guard !Task.isCancelled, generation == selectionGeneration, activeChat?.id == current.id else { return }
                await handleStreamEvent(event, chatID: current.id, storeGeneration: storeGen)
            }

            guard !Task.isCancelled, generation == selectionGeneration, activeChat?.id == current.id else { return }
            streamBuffer.flushNow()
            isStreaming = false
            streamBuffer.reset()

            await refreshAfterStream(chatID: current.id, generation: generation)
        } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
            guard !Task.isCancelled, generation == selectionGeneration else { return }
            if let evictedID = targetChatID {
                try? await offlineStore.evictChat(id: evictedID, expectedStoreGeneration: storeGen)
                guard !Task.isCancelled, generation == selectionGeneration else { return }
                chats.removeAll { $0.id == evictedID }
                if activeChat?.id == evictedID { clearEvictedActiveChat() }
                onChatEvicted?(evictedID)
            }
            isStreaming = false
            streamBuffer.reset()
            errorMessage = apiError.errorDescription ?? apiError.localizedDescription
        } catch {
            if Task.isCancelled || error is CancellationError {
                return
            }
            guard generation == selectionGeneration else { return }
            if targetChatID == nil || activeChat?.id == targetChatID {
                isStreaming = false
                streamBuffer.reset()
                errorMessage = error.localizedDescription
            }
        }
    }

    private func refreshAfterStream(chatID: String, generation: UInt64) async {
        let storeGen = await offlineStore.storeGeneration
        guard !Task.isCancelled, generation == selectionGeneration else { return }
        do {
            let rawUpdated = try await client.getChat(id: chatID)
            guard !Task.isCancelled, generation == selectionGeneration, activeChat?.id == chatID else { return }
            if rawUpdated.isLocalScope {
                try? await offlineStore.evictChat(id: chatID, expectedStoreGeneration: storeGen)
                chats.removeAll { $0.id == chatID }
                clearEvictedActiveChat()
                onChatEvicted?(chatID)
                return
            }
            let updated = rawUpdated.filteringLocalScope()
            activeChat = updated
            if let rawWidgets = try? await client.listCanvasWidgets(chatID: chatID) {
                guard !Task.isCancelled, generation == selectionGeneration, activeChat?.id == chatID else { return }
                let updatedWidgets = rawWidgets.filter { !$0.isLocalScope }
                widgets = updatedWidgets
                try? await offlineStore.cacheChatDetail(updated, widgets: updatedWidgets, expectedStoreGeneration: storeGen)
            } else {
                guard !Task.isCancelled, generation == selectionGeneration, activeChat?.id == chatID else { return }
                try? await offlineStore.cacheChatDetail(updated, expectedStoreGeneration: storeGen)
            }
        } catch let apiError as TonaAPIError where apiError.statusCode == 403 || apiError.statusCode == 404 {
            guard !Task.isCancelled, generation == selectionGeneration else { return }
            try? await offlineStore.evictChat(id: chatID, expectedStoreGeneration: storeGen)
            chats.removeAll { $0.id == chatID }
            if activeChat?.id == chatID { clearEvictedActiveChat() }
            onChatEvicted?(chatID)
            return
        } catch {
            // Keep streamed messages on transient post-stream refresh failure.
        }
        guard !Task.isCancelled, generation == selectionGeneration else { return }
        chats = await offlineStore.cachedChats()
    }

    private func handleStreamEvent(
        _ event: ChatStreamEvent,
        chatID: String,
        storeGeneration: UInt64
    ) async {
        switch event {
        case let .start(meta):
            if meta.isLocalScope {
                chats.removeAll { $0.id == meta.id }
                if activeChat?.id == meta.id {
                    clearEvictedActiveChat()
                    streamBuffer.reset()
                    isStreaming = false
                }
                onChatEvicted?(meta.id)
                try? await offlineStore.evictChat(id: meta.id, expectedStoreGeneration: storeGeneration)
                return
            }
            if let idx = chats.firstIndex(where: { $0.id == meta.id }) {
                chats[idx] = meta
            }
        case let .delta(text, _):
            streamBuffer.append(text)
        case let .done(message):
            streamBuffer.reset()
            isStreaming = false
            guard let sanitized = ChatSelectionPolicy.sanitizedStreamMessage(message) else { return }
            if activeChat?.id == chatID {
                activeChat?.messages.append(sanitized)
            }
        case let .contextTooLong(message, _):
            errorMessage = message
        case let .error(_, message):
            errorMessage = message
        }
    }
}

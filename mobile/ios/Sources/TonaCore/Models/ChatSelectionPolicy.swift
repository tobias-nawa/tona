// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum ChatStreamEvent: Equatable, Sendable {
    case start(ChatMeta)
    case delta(text: String, reasoning: String)
    case done(ChatMessage)
    case contextTooLong(message: String, lookbackEnabled: Bool)
    /// The server marked the message being streamed as local scope; the client discards it.
    case droppedLocalScope
    case error(code: String, message: String)
}

public enum ChatSelectionPolicy: Sendable {
    /// Preserves the active chat across reconnects/refreshes when it is still present or actively
    /// streaming; falls back to the first chat only when unselected or deleted.
    public static func resolveActiveChatID(
        currentActiveID: String?,
        refreshedChats: [ChatMeta],
        isStreaming: Bool
    ) -> String? {
        if let currentActiveID {
            if isStreaming || refreshedChats.contains(where: { $0.id == currentActiveID }) {
                return currentActiveID
            }
        }
        return refreshedChats.first?.id
    }

    public static func sanitizedStreamMessage(_ message: ChatMessage) -> ChatMessage? {
        guard !message.isLocalScope else { return nil }
        return message.filteringLocalScope()
    }

    /// Returns true when a non-streaming active chat should be evicted after a background sync
    /// because it is absent from both the synced chat list and cached detail store.
    public static func shouldEvictActiveChatAfterSync(
        activeChatID: String?,
        cachedChats: [ChatMeta],
        hasCachedDetail: Bool,
        isStreaming: Bool
    ) -> Bool {
        guard let activeChatID, !isStreaming else { return false }
        if cachedChats.contains(where: { $0.id == activeChatID }) {
            return false
        }
        return !hasCachedDetail
    }

    /// Returns true when a non-streaming active chat still appears in the synced list
    /// but its cached detail/widgets were invalidated by a sync delta and must be refreshed.
    public static func shouldRefreshInvalidatedActiveChatAfterSync(
        activeChatID: String?,
        cachedChats: [ChatMeta],
        hasCachedDetail: Bool,
        isStreaming: Bool
    ) -> Bool {
        guard let activeChatID, !isStreaming else { return false }
        return cachedChats.contains(where: { $0.id == activeChatID }) && !hasCachedDetail
    }

    /// Upserts a hydrated chat's metadata into the chat list, preserving recency order when inserting.
    public static func upsertChatMeta(_ meta: ChatMeta, into chats: [ChatMeta]) -> [ChatMeta] {
        guard !meta.isDeleted, !meta.isLocalScope else {
            return chats.filter { $0.id != meta.id }
        }
        var updated = chats
        if let idx = updated.firstIndex(where: { $0.id == meta.id }) {
            updated[idx] = meta
        } else {
            let insertIdx = updated.firstIndex(where: { meta.updated > $0.updated }) ?? updated.endIndex
            updated.insert(meta, at: insertIdx)
        }
        return updated
    }
}

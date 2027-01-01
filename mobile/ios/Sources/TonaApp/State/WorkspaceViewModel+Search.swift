// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore

extension WorkspaceViewModel {
    public func removeSearchHit(kind: String, src: String) {
        searchEvictionGeneration &+= 1
        searchHits.removeAll { $0.matches(kind: kind, src: src) }
    }

    public func pruneUnavailableSearchHits() async {
        guard !searchHits.isEmpty else { return }
        let gen = sessionGeneration
        let current = searchHits
        let filtered = await offlineStore.filterAvailableSearchHits(current)
        guard sessionGeneration == gen, searchHits == current else { return }
        searchHits = filtered
    }

    public func cancelSearch() { searchTask?.cancel(); searchTask = nil }

    public func scheduleSearch(_ query: String, isOnline: Bool, debounceNanoseconds: UInt64 = 200_000_000) {
        searchTask?.cancel()
        searchQuery = query
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            searchTask = nil
            searchHits = []
            return
        }
        searchTask = Task { [weak self] in
            if debounceNanoseconds > 0 {
                try? await Task.sleep(nanoseconds: debounceNanoseconds)
            }
            guard let self, !Task.isCancelled else { return }
            await self.performSearch(query, isOnline: isOnline)
        }
    }

    private func isSearchCurrent(session gen: UInt64, query: String) -> Bool {
        !Task.isCancelled && sessionGeneration == gen && searchQuery == query
    }

    /// Hits fetched before a sync change or a local eviction are re-checked against the store,
    /// so an entry that became local-only or was removed meanwhile is not written back.
    private func commitSearchHits(
        _ hits: [SearchHit], session gen: UInt64, query: String, syncGen: UInt64, evictionGen: UInt64
    ) async {
        var visible = hits
        if await offlineStore.syncMutationGeneration != syncGen || searchEvictionGeneration != evictionGen {
            visible = await offlineStore.filterAvailableSearchHits(hits)
        }
        guard isSearchCurrent(session: gen, query: query) else { return }
        // The eviction counter can advance during the store hop above; filter again then.
        if searchEvictionGeneration != evictionGen {
            visible = await offlineStore.filterAvailableSearchHits(visible)
            guard isSearchCurrent(session: gen, query: query) else { return }
        }
        searchHits = visible
    }

    public func performSearch(_ query: String, isOnline: Bool) async {
        let gen = sessionGeneration
        let evictionGen = searchEvictionGeneration
        searchQuery = query
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            searchHits = []
            return
        }
        let syncGen = await offlineStore.syncMutationGeneration
        guard isSearchCurrent(session: gen, query: query) else { return }
        if isOnline && !client.isDemoMode {
            do {
                let remoteHits = try await client.search(query: trimmed, limit: 6)
                guard isSearchCurrent(session: gen, query: query) else { return }
                let supported = remoteHits.filter { Self.supportedSearchKinds.contains($0.kind) && !$0.isLocalScope }
                await commitSearchHits(supported, session: gen, query: query, syncGen: syncGen, evictionGen: evictionGen)
                return
            } catch is CancellationError {
                return
            } catch let urlError as URLError where urlError.code == .cancelled {
                return
            } catch {
                guard isSearchCurrent(session: gen, query: query) else { return }
                // Fall back to offline search only when the remote request fails.
            }
        }
        let offlineHits = await offlineStore.searchOffline(query: trimmed, limit: 6)
        guard isSearchCurrent(session: gen, query: query) else { return }
        await commitSearchHits(offlineHits, session: gen, query: query, syncGen: syncGen, evictionGen: evictionGen)
    }
}

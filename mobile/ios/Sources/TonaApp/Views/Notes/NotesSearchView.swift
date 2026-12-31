// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct NotesSearchView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.colorScheme) private var scheme

    @State private var query = ""
    @State private var navigationPath: [String] = []
    @FocusState private var searchFocused: Bool

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        NavigationStack(path: $navigationPath) {
            VStack(spacing: 0) {
                HStack(spacing: 8) {
                    Image(systemName: "magnifyingglass")
                        .font(TonaFont.subheadline())
                        .foregroundStyle(palette.muted)
                    TextField(appState.t("notes.searchPlaceholder"), text: $query)
                        .font(TonaFont.body())
                        .foregroundStyle(palette.ink)
                        .focused($searchFocused)
                        .textInputAutocapitalization(.never)
                        .accessibilityIdentifier("notes.searchField")
                    if !query.isEmpty {
                        Button {
                            query = ""
                            workspaceVM.scheduleSearch("", isOnline: appState.isHostReachable, debounceNanoseconds: 0)
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(palette.muted)
                                .frame(minWidth: 44, minHeight: 44)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(appState.t("common.clear"))
                        .accessibilityIdentifier("notes.searchClearButton")
                    }
                }
                .padding(.leading, 12)
                .padding(.trailing, query.isEmpty ? 12 : 0)
                .frame(minHeight: 44)
                .background(palette.surface)
                .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                .padding(.horizontal, 16)
                .padding(.top, 12)
                .padding(.bottom, 8)

                if !appState.isHostReachable && !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    Text(appState.t("hostOnly.searchHint"))
                        .font(TonaFont.caption())
                        .foregroundStyle(palette.muted)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 16)
                        .padding(.bottom, 6)
                }

                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        if query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            recentNotesSection(palette: palette)
                        } else {
                            searchResultsSection(palette: palette)
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.bottom, 24)
                }
                .scrollDismissesKeyboard(.interactively)
                .onTapGesture { searchFocused = false }
                .refreshable {
                    if appState.isHostReachable && !appState.isDemoMode && !appState.isUITesting {
                        await appState.syncNow()
                    } else {
                        await workspaceVM.loadNotes(
                            isOnline: appState.isHostReachable,
                            isDemoMode: appState.isDemoMode || appState.isUITesting
                        )
                    }
                }
            }
            .background(palette.sheet.ignoresSafeArea())
            .navigationTitle(appState.t("notes.heading"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(palette.sheet, for: .navigationBar)
            .toolbarBackground(.visible, for: .navigationBar)
            .navigationDestination(for: String.self) { path in
                NoteDetailView(notePath: path)
                    .id(path)
            }
            .onChange(of: query) { _, newValue in
                workspaceVM.scheduleSearch(newValue, isOnline: appState.isHostReachable)
            }
            .onDisappear {
                workspaceVM.cancelSearch()
            }
            .onChange(of: appState.pendingNotePath) { _, newPath in
                if let newPath {
                    appState.pendingNotePath = nil
                    navigationPath = [newPath]
                }
            }
            .onAppear {
                if let pending = appState.pendingNotePath {
                    appState.pendingNotePath = nil
                    navigationPath = [pending]
                }
            }
        }
    }

    @ViewBuilder
    private func recentNotesSection(palette: TonaPalette) -> some View {
        groupHeader(appState.t("notes.recent"), count: workspaceVM.notePages.count, palette: palette)
        ForEach(workspaceVM.notePages) { node in
            let isPending = appState.syncSnapshot.pendingNotePaths.contains(node.path)
            NavigationLink(value: node.path) {
                noteRow(
                    title: node.name,
                    snippet: node.snippet,
                    date: node.updatedLabel,
                    isPendingSync: isPending,
                    palette: palette
                )
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("note.row.\(node.path)")
        }
    }

    @ViewBuilder
    private func searchResultsSection(palette: TonaPalette) -> some View {
        let noteHits = workspaceVM.searchHits.filter { $0.kind == "note" }
        let docHits = workspaceVM.searchHits.filter { $0.kind == "document" }
        let chatHits = workspaceVM.searchHits.filter { $0.kind == "chat" }
        let todoHits = workspaceVM.searchHits.filter { $0.kind == "todo" }

        if !noteHits.isEmpty {
            groupHeader(appState.t("notes.heading"), count: noteHits.count, palette: palette)
            ForEach(noteHits) { hit in
                NavigationLink(value: hit.src) {
                    noteRow(title: hit.title, snippet: hit.snippet, date: nil, isPendingSync: false, palette: palette)
                }
                .buttonStyle(.plain)
            }
        }
        if !docHits.isEmpty {
            groupHeader(appState.t("docs.heading"), count: docHits.count, palette: palette)
            ForEach(docHits) { hit in
                Button {
                    appState.openDocument(id: hit.src)
                } label: {
                    noteRow(title: hit.title, snippet: hit.snippet, date: nil, isPendingSync: false, palette: palette)
                }
                .buttonStyle(.plain)
            }
        }
        if !chatHits.isEmpty {
            groupHeader(appState.t("chat.title"), count: chatHits.count, palette: palette)
            ForEach(chatHits) { hit in
                Button {
                    appState.openChat(id: hit.src)
                } label: {
                    noteRow(title: hit.title, snippet: hit.snippet, date: nil, isPendingSync: false, palette: palette)
                }
                .buttonStyle(.plain)
            }
        }
        if !todoHits.isEmpty {
            groupHeader(appState.t("todos.heading"), count: todoHits.count, palette: palette)
            ForEach(todoHits) { hit in
                Button {
                    appState.openTodo(id: hit.src)
                } label: {
                    noteRow(title: hit.title, snippet: hit.snippet, date: nil, isPendingSync: false, palette: palette)
                }
                .buttonStyle(.plain)
            }
        }
        if noteHits.isEmpty && docHits.isEmpty && chatHits.isEmpty && todoHits.isEmpty {
            Text(appState.t("notes.noMatches"))
                .font(TonaFont.subheadline())
                .foregroundStyle(palette.muted)
                .frame(maxWidth: .infinity)
                .padding(.top, 32)
        }
    }

    private func groupHeader(_ title: String, count: Int, palette: TonaPalette) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text("\(count)").font(TonaFont.mono(.caption))
        }
        .font(TonaFont.caption(weight: .semibold))
        .foregroundStyle(palette.muted)
        .padding(.top, 14)
        .padding(.bottom, 6)
    }

    private func noteRow(
        title: String,
        snippet: String?,
        date: String?,
        isPendingSync: Bool,
        palette: TonaPalette
    ) -> some View {
        VStack(spacing: 0) {
            HStack(alignment: .top, spacing: 10) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(title)
                            .font(TonaFont.callout(weight: .medium))
                            .foregroundStyle(palette.ink)
                        if isPendingSync {
                            Text(appState.t("sync.pendingBadge"))
                                .font(TonaFont.caption2(weight: .semibold))
                                .foregroundStyle(palette.accent)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(palette.activeSoft)
                                .clipShape(Capsule())
                        }
                    }
                    if let snippet, !snippet.isEmpty {
                        Text(cleanSnippet(snippet))
                            .font(TonaFont.footnote())
                            .foregroundStyle(palette.muted)
                            .lineLimit(1)
                    }
                }
                Spacer(minLength: 8)
                if let date, !date.isEmpty {
                    Text(date)
                        .font(TonaFont.caption())
                        .foregroundStyle(palette.faint)
                }
                Image(systemName: "chevron.right")
                    .font(TonaFont.caption(weight: .semibold))
                    .foregroundStyle(palette.faint)
                    .padding(.top, 3)
            }
            .padding(.vertical, 12)
            .contentShape(Rectangle())
            Divider().overlay(palette.lineSubtle)
        }
    }

    private func cleanSnippet(_ raw: String) -> String {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while text.hasPrefix("#") || text.hasPrefix("- ") || text.hasPrefix("* ") {
            if text.hasPrefix("#") {
                text = String(text.dropFirst()).trimmingCharacters(in: .whitespaces)
            } else {
                text = String(text.dropFirst(2)).trimmingCharacters(in: .whitespaces)
            }
        }
        return text
            .replacingOccurrences(of: "`", with: "")
            .replacingOccurrences(of: "**", with: "")
    }
}

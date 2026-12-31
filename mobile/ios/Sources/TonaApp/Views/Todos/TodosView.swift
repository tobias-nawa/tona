// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct TodosView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.colorScheme) private var scheme

    @State private var quickAddText = ""
    @State private var isReordering = false
    @State private var navPath: [TodoItem] = []
    @State private var openTodoTask: Task<Void, Never>?
    @FocusState private var quickAddFocused: Bool

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        NavigationStack(path: $navPath) {
            VStack(spacing: 0) {
                VStack(spacing: 12) {
                    TonaSegmentedControl(
                        items: TodoFilterView.allCases,
                        selection: $workspaceVM.todoFilter,
                        idPrefix: "todos.filter"
                    ) { item in
                        switch item {
                        case .today: return appState.t("todos.today")
                        case .upcoming: return appState.t("todos.upcoming")
                        case .lists: return appState.t("todos.lists")
                        }
                    }

                    HStack(spacing: 8) {
                        Image(systemName: "plus")
                            .font(TonaFont.subheadline())
                            .foregroundStyle(palette.muted)
                        TextField(appState.t("todos.addPlaceholder"), text: $quickAddText)
                            .font(TonaFont.body())
                            .foregroundStyle(palette.ink)
                            .focused($quickAddFocused)
                            .onSubmit { submitQuickAdd() }
                            .accessibilityIdentifier("todos.addField")
                        if !quickAddText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            Button(appState.t("todos.addButton")) {
                                submitQuickAdd()
                            }
                            .font(TonaFont.subheadline(weight: .semibold))
                            .foregroundStyle(palette.accent)
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("todos.addButton")
                        }
                    }
                    .padding(.horizontal, 12)
                    .frame(height: 44)
                    .background(palette.subpane)
                    .overlay(
                        RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                            .stroke(palette.line, lineWidth: 1)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                }
                .padding(.horizontal, 16)
                .padding(.top, 12)
                .padding(.bottom, 8)

                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        todoContent(palette: palette)
                    }
                    .padding(.horizontal, 16)
                    .padding(.bottom, 24)
                }
                .scrollDismissesKeyboard(.interactively)
                .onTapGesture { quickAddFocused = false }
                .refreshable {
                    if appState.isHostReachable && !appState.isDemoMode && !appState.isUITesting {
                        await appState.syncNow()
                    } else {
                        await workspaceVM.loadTodos(
                            isOnline: appState.isHostReachable,
                            isDemoMode: appState.isDemoMode || appState.isUITesting
                        )
                    }
                }
            }
            .background(palette.sheet.ignoresSafeArea())
            .navigationTitle(appState.t("todos.heading"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbarBackground(palette.sheet, for: .navigationBar)
            .toolbarBackground(.visible, for: .navigationBar)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button(isReordering ? appState.t("todos.reorderDone") : appState.t("todos.reorder")) {
                        withAnimation(.easeInOut(duration: 0.14)) {
                            isReordering.toggle()
                        }
                    }
                    .font(TonaFont.subheadline(weight: .medium))
                    .foregroundStyle(palette.accent)
                    .accessibilityIdentifier("todos.reorderToggle")
                }
            }
            .onChange(of: workspaceVM.todoFilter) { _, _ in
                Task {
                    await workspaceVM.loadTodos(
                        isOnline: false,
                        isDemoMode: appState.isDemoMode || appState.isUITesting
                    )
                }
            }
            .navigationDestination(for: TodoItem.self) { todo in
                TodoDetailView(item: todo)
                    .id(todo.id)
            }
            .onChange(of: appState.pendingTodoID) { _, newID in
                openPendingTodo(id: newID)
            }
            .onAppear {
                openPendingTodo(id: appState.pendingTodoID)
            }
            .onDisappear {
                openTodoTask?.cancel()
                openTodoTask = nil
            }
        }
    }

    @ViewBuilder
    private func todoContent(palette: TonaPalette) -> some View {
        switch workspaceVM.todoFilter {
        case .today:
            todoSectionRows(workspaceVM.todos, hideTodayLabel: true, palette: palette)
        case .upcoming:
            let todayItems = workspaceVM.todos.filter(\.isDueTodayOrOverdue)
            let laterItems = workspaceVM.todos.filter { !$0.isDueTodayOrOverdue }
            groupHeader(appState.t("todos.today"), count: todayItems.count, palette: palette)
            todoSectionRows(todayItems, hideTodayLabel: true, palette: palette)
            groupHeader(appState.t("todos.upcoming"), count: laterItems.count, palette: palette)
            todoSectionRows(laterItems, hideTodayLabel: false, palette: palette)
        case .lists:
            let fallbackList = appState.t("todos.general")
            let grouped = Dictionary(grouping: workspaceVM.todos) { $0.listName ?? fallbackList }
            ForEach(grouped.keys.sorted(), id: \.self) { listName in
                let items = grouped[listName] ?? []
                groupHeader(listName, count: items.filter { !$0.done }.count, palette: palette)
                todoSectionRows(items, hideTodayLabel: false, palette: palette)
            }
        }
    }

    @ViewBuilder
    private func todoSectionRows(_ items: [TodoItem], hideTodayLabel: Bool, palette: TonaPalette) -> some View {
        ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
            todoRow(
                item,
                index: index,
                siblings: items,
                hideTodayLabel: hideTodayLabel,
                palette: palette
            )
        }
    }

    private func groupHeader(_ title: String, count: Int, palette: TonaPalette) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text("\(count)")
                .font(TonaFont.mono(.caption))
        }
        .font(TonaFont.caption(weight: .semibold))
        .foregroundStyle(palette.muted)
        .padding(.top, 16)
        .padding(.bottom, 6)
    }

    private func todoRow(
        _ item: TodoItem,
        index: Int,
        siblings: [TodoItem],
        hideTodayLabel: Bool,
        palette: TonaPalette
    ) -> some View {
        VStack(spacing: 0) {
            HStack(alignment: .top, spacing: 6) {
                // Completed checkboxes use calm neutral inkSoft, never cta.
                Button {
                    Task { await workspaceVM.toggleTodo(item) }
                } label: {
                    ZStack {
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .fill(item.done ? palette.inkSoft : palette.sheet)
                            .overlay(
                                RoundedRectangle(cornerRadius: 5, style: .continuous)
                                    .stroke(item.done ? palette.inkSoft : palette.lineStrong, lineWidth: 1.5)
                            )
                            .frame(width: 20, height: 20)
                        if item.done {
                            Image(systemName: "checkmark")
                                .font(TonaFont.caption2(weight: .bold))
                                .foregroundStyle(palette.sheet)
                        }
                    }
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("todo.checkbox.\(item.id)")
                .accessibilityLabel(item.title)
                .accessibilityValue(item.done ? appState.t("common.done") : appState.t("common.open"))

                NavigationLink(value: item) {
                    HStack {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(item.title)
                                .font(TonaFont.callout(weight: .medium))
                                .foregroundStyle(item.done ? palette.muted : palette.ink)
                                .strikethrough(item.done)
                                .multilineTextAlignment(.leading)

                            metaLine(item: item, hideTodayLabel: hideTodayLabel, palette: palette)
                        }
                        Spacer(minLength: 8)
                        if !isReordering {
                            Image(systemName: "chevron.right")
                                .font(TonaFont.caption(weight: .semibold))
                                .foregroundStyle(palette.faint)
                        }
                    }
                    .padding(.vertical, 10)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                if isReordering {
                    reorderControls(item: item, index: index, siblings: siblings, palette: palette)
                }
            }
            .padding(.vertical, 2)
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("todo.row.\(item.id)")
            Divider().overlay(palette.lineSubtle)
        }
    }

    private func reorderControls(
        item: TodoItem,
        index: Int,
        siblings: [TodoItem],
        palette: TonaPalette
    ) -> some View {
        HStack(spacing: 0) {
            Button {
                Task { await workspaceVM.moveTodo(in: siblings, fromIndex: index, toIndex: index - 1) }
            } label: {
                Image(systemName: "arrow.up")
                    .font(TonaFont.caption(weight: .semibold))
                    .foregroundStyle(index > 0 ? palette.accent : palette.faint)
                    .frame(width: 28, height: 28)
                    .background(palette.surface)
                    .clipShape(RoundedRectangle(cornerRadius: TonaRadius.xs, style: .continuous))
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(index == 0)
            .accessibilityLabel(appState.t("todos.moveUp"))
            .accessibilityIdentifier("todo.moveUp.\(item.id)")

            Button {
                Task { await workspaceVM.moveTodo(in: siblings, fromIndex: index, toIndex: index + 1) }
            } label: {
                Image(systemName: "arrow.down")
                    .font(TonaFont.caption(weight: .semibold))
                    .foregroundStyle(index + 1 < siblings.count ? palette.accent : palette.faint)
                    .frame(width: 28, height: 28)
                    .background(palette.surface)
                    .clipShape(RoundedRectangle(cornerRadius: TonaRadius.xs, style: .continuous))
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(index + 1 >= siblings.count)
            .accessibilityLabel(appState.t("todos.moveDown"))
            .accessibilityIdentifier("todo.moveDown.\(item.id)")
        }
    }

    @ViewBuilder
    private func metaLine(item: TodoItem, hideTodayLabel: Bool, palette: TonaPalette) -> some View {
        let rawDue = item.effectiveDueText
        let localizedDue = rawDue == "Today" ? appState.t("todos.today") : rawDue
        let showDue = !localizedDue.isEmpty && !(hideTodayLabel && rawDue == "Today")
        let showList = workspaceVM.todoFilter != .lists && !(item.listName ?? "").isEmpty
        if showDue || showList || !(item.sourceLabel ?? "").isEmpty {
            HStack(spacing: 8) {
                if showDue {
                    Text(localizedDue)
                        .foregroundStyle(item.dueBucket == "overdue" ? palette.danger : palette.muted)
                }
                if showList, let list = item.listName {
                    Text(list).foregroundStyle(palette.muted)
                }
                if let src = item.sourceLabel, !src.isEmpty {
                    Text(src)
                        .foregroundStyle(palette.accent)
                        .fontWeight(.medium)
                        .lineLimit(1)
                }
            }
            .font(TonaFont.caption())
        }
    }

    private func openPendingTodo(id: String?) {
        guard let id else { return }
        appState.pendingTodoID = nil
        openTodoTask?.cancel()
        let gen = workspaceVM.currentSessionGeneration
        openTodoTask = Task {
            if let todo = await workspaceVM.cachedTodo(id: id),
               !Task.isCancelled,
               workspaceVM.currentSessionGeneration == gen {
                navPath = [todo]
            }
        }
    }

    private func submitQuickAdd() {
        let raw = quickAddText
        quickAddText = ""
        quickAddFocused = false
        Task {
            // A refused add (for example an over-long title) puts the text back instead of losing it.
            let queued = await workspaceVM.addTodo(raw: raw)
            if !queued && quickAddText.isEmpty && !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                quickAddText = raw
            }
        }
    }
}

// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct TodosView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.colorScheme) private var scheme

    @State private var quickAddText = ""

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        NavigationStack {
            VStack(spacing: 0) {
                VStack(spacing: 12) {
                    TonaSegmentedControl(
                        items: TodoFilterView.allCases,
                        selection: $workspaceVM.todoFilter
                    ) { item in
                        switch item {
                        case .today: return appState.t("todos.today")
                        case .upcoming: return appState.t("todos.upcoming")
                        case .lists: return appState.t("todos.lists")
                        }
                    }

                    HStack(spacing: 8) {
                        Image(systemName: "plus")
                            .font(.system(size: 14))
                            .foregroundStyle(palette.muted)
                        TextField(appState.t("todos.addPlaceholder"), text: $quickAddText)
                            .font(.system(size: 16))
                            .foregroundStyle(palette.ink)
                            .onSubmit { submitQuickAdd() }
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
                .refreshable { await workspaceVM.loadTodos() }
            }
            .background(palette.sheet.ignoresSafeArea())
            .navigationTitle(appState.t("todos.heading"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(appState.t("todos.heading"))
                            .font(.system(size: 20, weight: .semibold))
                            .foregroundStyle(palette.ink)
                        Text("\(workspaceVM.todoCounts.upcoming)")
                            .font(.system(size: 12.5, weight: .medium, design: .monospaced))
                            .foregroundStyle(palette.muted)
                    }
                }
            }
            .onChange(of: workspaceVM.todoFilter) { _, _ in
                Task { await workspaceVM.loadTodos() }
            }
        }
    }

    @ViewBuilder
    private func todoContent(palette: TonaPalette) -> some View {
        switch workspaceVM.todoFilter {
        case .today:
            ForEach(workspaceVM.todos) { item in
                todoRow(item, hideTodayLabel: true, palette: palette)
            }
        case .upcoming:
            let todayItems = workspaceVM.todos.filter { $0.dueBucket == "today" }
            let laterItems = workspaceVM.todos.filter { $0.dueBucket != "today" }
            groupHeader(appState.t("todos.today"), count: todayItems.count, palette: palette)
            ForEach(todayItems) { item in
                todoRow(item, hideTodayLabel: true, palette: palette)
            }
            groupHeader(appState.t("todos.upcoming"), count: laterItems.count, palette: palette)
            ForEach(laterItems) { item in
                todoRow(item, hideTodayLabel: false, palette: palette)
            }
        case .lists:
            let grouped = Dictionary(grouping: workspaceVM.todos) { $0.listName ?? "General" }
            ForEach(grouped.keys.sorted(), id: \.self) { listName in
                let items = grouped[listName] ?? []
                groupHeader(listName, count: items.filter { !$0.done }.count, palette: palette)
                ForEach(items) { item in
                    todoRow(item, hideTodayLabel: false, palette: palette)
                }
            }
        }
    }

    private func groupHeader(_ title: String, count: Int, palette: TonaPalette) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text("\(count)")
                .font(.system(size: 12, design: .monospaced))
        }
        .font(.system(size: 12, weight: .semibold))
        .foregroundStyle(palette.muted)
        .padding(.top, 16)
        .padding(.bottom, 6)
    }

    private func todoRow(_ item: TodoItem, hideTodayLabel: Bool, palette: TonaPalette) -> some View {
        VStack(spacing: 0) {
            HStack(alignment: .top, spacing: 10) {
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
                                .font(.system(size: 11, weight: .bold))
                                .foregroundStyle(palette.sheet)
                        }
                    }
                    .frame(width: 32, height: 32)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                NavigationLink {
                    TodoDetailView(item: item)
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(item.title)
                                .font(.system(size: 14.5, weight: .medium))
                                .foregroundStyle(item.done ? palette.muted : palette.ink)
                                .strikethrough(item.done)
                                .multilineTextAlignment(.leading)

                            metaLine(item: item, hideTodayLabel: hideTodayLabel, palette: palette)
                        }
                        Spacer(minLength: 8)
                        Image(systemName: "chevron.right")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(palette.faint)
                    }
                    .padding(.top, 4)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            .padding(.vertical, 8)
            Divider().overlay(palette.lineSubtle)
        }
    }

    @ViewBuilder
    private func metaLine(item: TodoItem, hideTodayLabel: Bool, palette: TonaPalette) -> some View {
        let due = item.effectiveDueText
        let showDue = !due.isEmpty && !(hideTodayLabel && due == "Today")
        let showList = workspaceVM.todoFilter != .lists && !(item.listName ?? "").isEmpty
        if showDue || showList || !(item.sourceLabel ?? "").isEmpty {
            HStack(spacing: 8) {
                if showDue {
                    Text(due).foregroundStyle(palette.muted)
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
            .font(.system(size: 12))
        }
    }

    private func submitQuickAdd() {
        let raw = quickAddText
        quickAddText = ""
        Task { await workspaceVM.addTodo(raw: raw) }
    }
}

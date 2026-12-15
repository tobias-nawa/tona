// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore
import UIKit

public struct TodoDetailView: View {
    @State private var item: TodoItem
    @State private var lastSavedTitle: String
    @State private var newStepText = ""
    @State private var askText = ""
    @State private var sessionGeneration: UInt64?
    @State private var isUnavailable = false
    @State private var syncReconcileTask: Task<Void, Never>?

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme
    @Environment(\.scenePhase) private var scenePhase

    public init(item: TodoItem) {
        self._item = State(initialValue: item)
        self._lastSavedTitle = State(initialValue: item.title)
    }

    private var dueOptions: [TodoDueOption] {
        TodoDueOption.standardOptions(language: appState.language)
    }

    private var listOptions: [String] {
        var names = workspaceVM.todoLists.map(\.name).filter { !$0.isEmpty }
        if let current = item.listName, !current.isEmpty, !names.contains(current) {
            names.append(current)
        }
        if !names.contains("General") {
            names.insert("General", at: 0)
        }
        return names
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    TextField(appState.t("todos.titlePlaceholder"), text: $item.title, axis: .vertical)
                        .font(TonaFont.title3())
                        .foregroundStyle(palette.ink)
                        .onSubmit { saveTitle() }
                        .accessibilityIdentifier("todo.detail.title")

                    propertyStrip(palette: palette)

                    if let srcLabel = item.sourceLabel, !srcLabel.isEmpty {
                        sourceBlock(label: srcLabel, palette: palette)
                    }

                    stepsSection(palette: palette)

                    Button(role: .destructive) {
                        guard !isUnavailable else { return }
                        isUnavailable = true
                        let capturedGen = sessionGeneration ?? workspaceVM.currentSessionGeneration
                        Task {
                            await workspaceVM.deleteTodo(id: item.id, expectedSessionGeneration: capturedGen)
                            dismiss()
                        }
                    } label: {
                        Label(appState.t("todos.delete"), systemImage: "trash")
                            .font(TonaFont.subheadline(weight: .medium))
                            .foregroundStyle(palette.danger)
                            .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
                    }
                    .buttonStyle(.plain)
                    .padding(.top, 8)
                    .accessibilityIdentifier("todo.detail.deleteButton")
                }
                .padding(16)
            }
            .scrollDismissesKeyboard(.interactively)
            .onTapGesture { dismissKeyboard() }

            stickyAskBar(palette: palette)
        }
        .background(palette.sheet.ignoresSafeArea())
        .navigationBarTitleDisplayMode(.inline)
        .toolbarBackground(palette.sheet, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button(item.done ? appState.t("todos.reopen") : appState.t("common.done")) {
                    guard !isUnavailable else { return }
                    let trimmed = item.title.trimmingCharacters(in: .whitespacesAndNewlines)
                    let pendingTitle = (!trimmed.isEmpty && trimmed != lastSavedTitle) ? trimmed : nil
                    let request = TodoUpdateRequest(title: pendingTitle, done: !item.done)
                    let capturedGen = sessionGeneration ?? workspaceVM.currentSessionGeneration
                    Task {
                        if let updated = await workspaceVM.updateTodo(
                            id: item.id,
                            request: request,
                            expectedSessionGeneration: capturedGen
                        ) {
                            item = updated
                            lastSavedTitle = updated.title
                        }
                    }
                }
                .font(TonaFont.subheadline(weight: .medium))
                .foregroundStyle(palette.accent)
                .accessibilityIdentifier("todo.detail.doneButton")
            }
        }
        .onAppear {
            if sessionGeneration == nil {
                sessionGeneration = workspaceVM.currentSessionGeneration
            }
        }
        .onChange(of: appState.syncSnapshot.lastSyncDate) { _, newDate in
            guard newDate != nil else { return }
            syncReconcileTask?.cancel()
            syncReconcileTask = Task { await reconcileAfterSync() }
        }
        .onDisappear {
            syncReconcileTask?.cancel()
            syncReconcileTask = nil
            if !isUnavailable {
                saveTitle()
            }
        }
        .onChange(of: scenePhase) { _, newPhase in
            if (newPhase == .inactive || newPhase == .background) && !isUnavailable {
                saveTitle(normalizeField: false)
            }
        }
    }

    private func propertyStrip(palette: TonaPalette) -> some View {
        let rawDue = item.effectiveDueText
        let dueDisplay: String
        if rawDue.isEmpty {
            dueDisplay = appState.t("todos.noDueDate")
        } else if rawDue == "Today" {
            dueDisplay = appState.t("todos.today")
        } else {
            dueDisplay = rawDue
        }
        let currentListLabel = (item.listName == nil || item.listName == "General")
            ? appState.t("todos.general")
            : (item.listName ?? appState.t("todos.general"))
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Menu {
                    ForEach(dueOptions) { opt in
                        Button(opt.displayLabel) {
                            guard !isUnavailable else { return }
                            item.dueDate = opt.isoDate
                            if opt.bucket == "today" {
                                item.dueLabel = "Today"
                            } else if opt.bucket == "none" {
                                item.dueLabel = ""
                            } else {
                                item.dueLabel = opt.displayLabel
                            }
                            item.dueBucket = opt.bucket
                            let capturedGen = sessionGeneration ?? workspaceVM.currentSessionGeneration
                            Task {
                                _ = await workspaceVM.updateTodo(
                                    id: item.id,
                                    request: TodoUpdateRequest(dueDate: opt.isoDate, dueBucket: opt.bucket),
                                    expectedSessionGeneration: capturedGen
                                )
                            }
                        }
                    }
                } label: {
                    Label("\(appState.t("todos.due")): \(dueDisplay)", systemImage: "calendar")
                        .font(TonaFont.footnote(weight: .medium))
                        .foregroundStyle(palette.inkSoft)
                        .padding(.horizontal, 10)
                        .frame(minHeight: 32)
                        .background(palette.surface)
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                }

                Menu {
                    ForEach(listOptions, id: \.self) { opt in
                        Button(opt == "General" ? appState.t("todos.general") : opt) {
                            guard !isUnavailable else { return }
                            item.listName = opt
                            let capturedGen = sessionGeneration ?? workspaceVM.currentSessionGeneration
                            Task {
                                _ = await workspaceVM.updateTodo(
                                    id: item.id,
                                    request: TodoUpdateRequest(listName: opt),
                                    expectedSessionGeneration: capturedGen
                                )
                            }
                        }
                    }
                } label: {
                    Label(currentListLabel, systemImage: "folder")
                        .font(TonaFont.footnote(weight: .medium))
                        .foregroundStyle(palette.inkSoft)
                        .padding(.horizontal, 10)
                        .frame(minHeight: 32)
                        .background(palette.surface)
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                }
            }
            Divider().overlay(palette.lineSubtle)
        }
    }

    private func sourceBlock(label: String, palette: TonaPalette) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(appState.t("todos.source"))
                .font(TonaFont.caption2(weight: .semibold))
                .foregroundStyle(palette.muted)
            Button {
                if item.sourceKind == "note", let ref = item.sourceRef {
                    appState.openNote(path: NotePage.stripLineFragment(ref))
                } else if let ref = item.sourceRef {
                    appState.openDocument(id: ref)
                }
            } label: {
                Label(label, systemImage: item.sourceKind == "note" ? "doc.text" : "doc")
                    .font(TonaFont.subheadline(weight: .medium))
                    .foregroundStyle(palette.accent)
            }
            .buttonStyle(.plain)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(palette.subpane)
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
    }

    private func stepsSection(palette: TonaPalette) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(appState.t("todos.steps"))
                Spacer()
                Text("\(item.subtasks.count)").font(TonaFont.mono(.caption))
            }
            .font(TonaFont.caption(weight: .semibold))
            .foregroundStyle(palette.muted)

            ForEach(Array(item.subtasks.enumerated()), id: \.offset) { idx, step in
                HStack(spacing: 6) {
                    Button {
                        item.subtasks[idx].done.toggle()
                        saveSubtasks()
                    } label: {
                        Image(systemName: step.done ? "checkmark.square.fill" : "square")
                            .font(TonaFont.title3(weight: .regular))
                            .foregroundStyle(step.done ? palette.inkSoft : palette.lineStrong)
                            .frame(minWidth: 44, minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(step.text)
                    .accessibilityValue(step.done ? appState.t("common.done") : appState.t("common.open"))

                    Text(step.text)
                        .font(TonaFont.subheadline())
                        .foregroundStyle(step.done ? palette.muted : palette.inkBody)
                        .strikethrough(step.done)
                    Spacer()
                }
                .padding(.vertical, 2)
                Divider().overlay(palette.lineSubtle)
            }

            HStack(spacing: 8) {
                Image(systemName: "plus")
                    .font(TonaFont.footnote())
                    .foregroundStyle(palette.muted)
                TextField(appState.t("todos.addStep"), text: $newStepText)
                    .font(TonaFont.callout())
                    .foregroundStyle(palette.ink)
                    .onSubmit { appendStep() }
            }
            .padding(.horizontal, 12)
            .frame(minHeight: 44)
            .background(palette.subpane)
            .overlay(
                RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                    .stroke(palette.line, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
        }
    }

    private func stickyAskBar(palette: TonaPalette) -> some View {
        let online = appState.isHostReachable
        return VStack(spacing: 8) {
            Divider().overlay(palette.lineSubtle)
            if !online {
                HostOnlyNoticeBanner(message: appState.t("hostOnly.notice"), accessibilityID: "todo.hostOnlyBanner")
                    .padding(.horizontal, 12)
                    .padding(.top, 8)
            }
            HStack(spacing: 8) {
                TextField(appState.t("todos.askPlaceholder"), text: $askText)
                    .font(TonaFont.body())
                    .foregroundStyle(palette.ink)
                    .disabled(!online)
                    .onSubmit { sendAsk() }
                Button(action: sendAsk) {
                    Image(systemName: "arrow.up")
                        .font(TonaFont.subheadline(weight: .semibold))
                        .foregroundStyle(palette.ctaInk)
                        .frame(width: 34, height: 34)
                        .background(online ? palette.cta : palette.muted.opacity(0.45))
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(!online || askText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .accessibilityLabel(appState.t("common.send"))
                .accessibilityIdentifier("todo.detail.sendButton")
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(palette.sheet)
            .overlay(
                RoundedRectangle(cornerRadius: TonaRadius.lg, style: .continuous)
                    .stroke(palette.lineStrong, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.lg, style: .continuous))
            .padding(.horizontal, 12)
            .padding(.bottom, 10)
        }
        .background(palette.sheet)
    }

    private func reconcileAfterSync() async {
        guard !appState.isDemoMode, !appState.isUITesting, !isUnavailable else { return }
        let currentID = item.id
        let cached = await appState.offlineStore.activeTodos().first(where: { $0.id == currentID })
        guard !Task.isCancelled, item.id == currentID, !isUnavailable else { return }
        guard let reconciled = TodoItem.reconcileAfterSync(
            current: item,
            lastSavedTitle: lastSavedTitle,
            cached: cached
        ) else {
            isUnavailable = true
            dismiss()
            return
        }
        item = reconciled.item
        lastSavedTitle = reconciled.lastSavedTitle
    }

    private func saveTitle(normalizeField: Bool = true) {
        guard !isUnavailable else { return }
        let trimmed = item.title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != lastSavedTitle else { return }
        guard !appState.showOnboarding,
              let capturedGen = sessionGeneration,
              workspaceVM.currentSessionGeneration == capturedGen else {
            return
        }
        if normalizeField {
            item.title = trimmed
        }
        lastSavedTitle = trimmed
        let todoID = item.id
        let vm = workspaceVM
        Task {
            _ = await vm.updateTodo(
                id: todoID,
                request: TodoUpdateRequest(title: trimmed),
                expectedSessionGeneration: capturedGen
            )
        }
    }

    private func appendStep() {
        let text = newStepText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        newStepText = ""
        item.subtasks.append(TodoSubtask(text: text, done: false))
        saveSubtasks()
    }

    private func saveSubtasks() {
        guard !isUnavailable else { return }
        let capturedGen = sessionGeneration ?? workspaceVM.currentSessionGeneration
        guard !appState.showOnboarding, workspaceVM.currentSessionGeneration == capturedGen else { return }
        Task {
            _ = await workspaceVM.updateTodo(
                id: item.id,
                request: TodoUpdateRequest(subtasks: item.subtasks),
                expectedSessionGeneration: capturedGen
            )
        }
    }

    private func sendAsk() {
        let q = askText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        dismissKeyboard()
        askText = ""
        appState.askInChat(prompt: appState.t("todos.askPromptPrefix", args: ["title": item.title, "question": q]))
    }

    private func dismissKeyboard() {
        UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
    }
}

// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore
import UIKit

public struct TodoDetailView: View {
    @State private var item: TodoItem
    @State private var newStepText = ""
    @State private var askText = ""

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme

    private let dueOptions = ["Today", "Apr 14", "Apr 16", "Apr 21"]
    private let listOptions = ["Finance / Tax", "Workshop", "Cloud / AWS", "Cloud / Ops"]

    public init(item: TodoItem) {
        self._item = State(initialValue: item)
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    TextField(appState.t("todos.titlePlaceholder"), text: $item.title, axis: .vertical)
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundStyle(palette.ink)
                        .onSubmit { saveTitle() }
                        .accessibilityIdentifier("todo.detail.title")

                    propertyStrip(palette: palette)

                    if let srcLabel = item.sourceLabel, !srcLabel.isEmpty {
                        sourceBlock(label: srcLabel, palette: palette)
                    }

                    stepsSection(palette: palette)

                    Button(role: .destructive) {
                        Task {
                            await workspaceVM.deleteTodo(id: item.id)
                            dismiss()
                        }
                    } label: {
                        Label(appState.t("todos.delete"), systemImage: "trash")
                            .font(.system(size: 14, weight: .medium))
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
                    Task {
                        if let updated = await workspaceVM.updateTodo(id: item.id, request: TodoUpdateRequest(done: !item.done)) {
                            item = updated
                        }
                    }
                }
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(palette.accent)
                .accessibilityIdentifier("todo.detail.doneButton")
            }
            ToolbarItemGroup(placement: .keyboard) {
                Spacer()
                Button(appState.t("common.done")) {
                    dismissKeyboard()
                }
            }
        }
    }

    private func propertyStrip(palette: TonaPalette) -> some View {
        let dueDisplay = item.effectiveDueText == "Today" ? appState.t("todos.today") : item.effectiveDueText
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Menu {
                    ForEach(dueOptions, id: \.self) { opt in
                        Button(opt == "Today" ? appState.t("todos.today") : opt) {
                            item.dueLabel = opt
                            Task {
                                _ = await workspaceVM.updateTodo(id: item.id, request: TodoUpdateRequest(dueDate: opt))
                            }
                        }
                    }
                } label: {
                    Label("\(appState.t("todos.due")): \(dueDisplay)", systemImage: "calendar")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(palette.inkSoft)
                        .padding(.horizontal, 10)
                        .frame(height: 32)
                        .background(palette.surface)
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                }

                Menu {
                    ForEach(listOptions, id: \.self) { opt in
                        Button(opt) {
                            item.listName = opt
                            Task {
                                _ = await workspaceVM.updateTodo(id: item.id, request: TodoUpdateRequest(listName: opt))
                            }
                        }
                    }
                } label: {
                    Label(item.listName ?? appState.t("todos.general"), systemImage: "folder")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(palette.inkSoft)
                        .padding(.horizontal, 10)
                        .frame(height: 32)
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
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(palette.muted)
            Button {
                if item.sourceKind == "note", let ref = item.sourceRef {
                    appState.openNote(path: ref)
                } else if let ref = item.sourceRef {
                    appState.openDocument(id: ref)
                }
            } label: {
                Label(label, systemImage: item.sourceKind == "note" ? "doc.text" : "doc")
                    .font(.system(size: 13.5, weight: .medium))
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
                Text("\(item.subtasks.count)").font(.system(size: 12, design: .monospaced))
            }
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(palette.muted)

            ForEach(Array(item.subtasks.enumerated()), id: \.offset) { idx, step in
                HStack(spacing: 10) {
                    Button {
                        item.subtasks[idx].done.toggle()
                        saveSubtasks()
                    } label: {
                        Image(systemName: step.done ? "checkmark.square.fill" : "square")
                            .font(.system(size: 18))
                            .foregroundStyle(step.done ? palette.inkSoft : palette.lineStrong)
                    }
                    .buttonStyle(.plain)

                    Text(step.text)
                        .font(.system(size: 14))
                        .foregroundStyle(step.done ? palette.muted : palette.inkBody)
                        .strikethrough(step.done)
                    Spacer()
                }
                .padding(.vertical, 6)
                Divider().overlay(palette.lineSubtle)
            }

            HStack(spacing: 8) {
                Image(systemName: "plus")
                    .font(.system(size: 13))
                    .foregroundStyle(palette.muted)
                TextField(appState.t("todos.addStep"), text: $newStepText)
                    .font(.system(size: 15))
                    .foregroundStyle(palette.ink)
                    .onSubmit { appendStep() }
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
                    .font(.system(size: 16))
                    .foregroundStyle(palette.ink)
                    .disabled(!online)
                    .onSubmit { sendAsk() }
                Button(action: sendAsk) {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(palette.ctaInk)
                        .frame(width: 34, height: 34)
                        .background(online ? palette.cta : palette.muted.opacity(0.45))
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                }
                .disabled(!online || askText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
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

    private func saveTitle() {
        Task {
            _ = await workspaceVM.updateTodo(id: item.id, request: TodoUpdateRequest(title: item.title))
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
        Task {
            _ = await workspaceVM.updateTodo(id: item.id, request: TodoUpdateRequest(subtasks: item.subtasks))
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

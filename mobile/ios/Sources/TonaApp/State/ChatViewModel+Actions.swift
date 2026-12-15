// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation
import TonaCore

extension ChatViewModel {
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
}

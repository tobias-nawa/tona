// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore
import UniformTypeIdentifiers

public struct ChatView: View {
    public let isSplitLayout: Bool

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var chatVM: ChatViewModel
    @EnvironmentObject private var workspaceVM: WorkspaceViewModel
    @Environment(\.colorScheme) private var scheme

    private enum PendingAttachAction {
        case scanDocument
        case pickFile
    }

    @State private var draftText = ""
    @State private var showVoiceSheet = false
    @State private var showAttachSheet = false
    @State private var showDocScanner = false
    @State private var showFileImporter = false
    @State private var attachSessionGeneration: UInt64?
    @State private var pendingAttachAction: PendingAttachAction?
    @FocusState private var composerFocused: Bool

    public init(isSplitLayout: Bool) {
        self.isSplitLayout = isSplitLayout
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        GeometryReader { proxy in
            let showCanvasSidePane = isSplitLayout && proxy.size.width >= 740
            ZStack(alignment: .leading) {
                HStack(spacing: 0) {
                    VStack(spacing: 0) {
                        topBar(palette: palette)
                        Divider().overlay(palette.lineSubtle)
                        messageStream(palette: palette)
                        composerDock(palette: palette)
                    }
                    .background(palette.sheet)

                    if showCanvasSidePane && chatVM.isCanvasOpen {
                        Divider().overlay(palette.line)
                        CanvasSheetView(isSidePane: true)
                            .frame(width: 360)
                    }
                }

                if !isSplitLayout && chatVM.isDrawerOpen {
                    ChatsDrawerView()
                        .transition(.move(edge: .leading).combined(with: .opacity))
                        .zIndex(20)
                }
            }
            .animation(.easeInOut(duration: 0.16), value: chatVM.isDrawerOpen)
            .sheet(isPresented: Binding(
                get: { !showCanvasSidePane && chatVM.isCanvasOpen },
                set: { chatVM.isCanvasOpen = $0 }
            )) {
                CanvasSheetView(isSidePane: false)
                    .tonaPrivacyCurtain()
                    .presentationDetents([.medium, .large])
                    .presentationDragIndicator(.visible)
            }
        }
        .sheet(isPresented: $showVoiceSheet) {
            VoiceDictationSheet { transcript in
                if draftText.isEmpty {
                    draftText = transcript
                } else {
                    draftText += " " + transcript
                }
                appState.showToast(appState.t("chat.transcribedToast"))
            }
            .tonaPrivacyCurtain()
            .presentationDetents([.medium])
        }
        .sheet(isPresented: $showAttachSheet, onDismiss: {
            guard let action = pendingAttachAction else { return }
            pendingAttachAction = nil
            switch action {
            case .scanDocument:
                attachSessionGeneration = workspaceVM.currentSessionGeneration
                showDocScanner = true
            case .pickFile:
                attachSessionGeneration = workspaceVM.currentSessionGeneration
                showFileImporter = true
            }
        }) {
            AttachSheetView(
                onScanDocument: {
                    pendingAttachAction = .scanDocument
                    showAttachSheet = false
                },
                onPickFile: {
                    pendingAttachAction = .pickFile
                    showAttachSheet = false
                },
                onPhotoLoaded: { filename, data, mimeType in
                    showAttachSheet = false
                    guard let capturedGen = attachSessionGeneration else { return }
                    uploadAttachment(
                        filename: filename,
                        data: data,
                        mimeType: mimeType,
                        openOnSuccess: false,
                        expectedSessionGeneration: capturedGen
                    )
                },
                onPhotoError: { message in
                    showAttachSheet = false
                    appState.showToast(message)
                }
            )
            .tonaPrivacyCurtain()
            .presentationDetents([.height(260)])
        }
        .fullScreenCover(isPresented: $showDocScanner) {
            DocumentScannerView(
                onCompletedPDF: { pdfData in
                    showDocScanner = false
                    guard let capturedGen = attachSessionGeneration else { return }
                    uploadAttachment(
                        filename: "scan.pdf",
                        data: pdfData,
                        mimeType: "application/pdf",
                        openOnSuccess: true,
                        expectedSessionGeneration: capturedGen
                    )
                },
                onCancel: { showDocScanner = false }
            )
            .tonaPrivacyCurtain()
        }
        .fileImporter(isPresented: $showFileImporter, allowedContentTypes: [.pdf, .image, .plainText]) { result in
            switch result {
            case let .success(url):
                guard let capturedGen = attachSessionGeneration else { return }
                importFileOffMainActor(url: url, expectedSessionGeneration: capturedGen)
            case let .failure(error):
                appState.showToast(error.localizedDescription)
            }
        }
        .onChange(of: appState.showOnboarding) { _, onboarding in
            if onboarding {
                showVoiceSheet = false
                showAttachSheet = false
                showDocScanner = false
                showFileImporter = false
                pendingAttachAction = nil
                attachSessionGeneration = nil
            }
        }
    }

    private func topBar(palette: TonaPalette) -> some View {
        HStack(spacing: 4) {
            if !isSplitLayout {
                Button {
                    chatVM.isDrawerOpen.toggle()
                } label: {
                    Image(systemName: "line.3.horizontal")
                        .font(TonaFont.body(weight: .medium))
                        .foregroundStyle(palette.inkSoft)
                        .frame(width: 44, height: 44)
                }
                .accessibilityLabel(appState.t("chat.title"))
                .accessibilityIdentifier("chat.drawerButton")
            }

            Menu {
                ForEach(chatVM.models) { model in
                    Button {
                        Task { await chatVM.selectModel(model, isOnline: appState.isHostReachable) }
                    } label: {
                        HStack {
                            Text(model.name)
                            if model.name == chatVM.activeModelName {
                                Image(systemName: "checkmark")
                            }
                        }
                    }
                }
            } label: {
                HStack(spacing: 6) {
                    Text(chatVM.activeModelName)
                        .font(TonaFont.callout(weight: .semibold))
                        .foregroundStyle(palette.ink)
                        .lineLimit(1)
                    Image(systemName: "chevron.down")
                        .font(TonaFont.caption2(weight: .semibold))
                        .foregroundStyle(palette.muted)
                }
                .padding(.horizontal, 6)
                .frame(minHeight: 36)
            }
            .disabled(!appState.isHostReachable)

            Spacer(minLength: 4)

            // 1:1 Desktop symmetry: [Canvas N] on top-right; + New chat lives in Chats Drawer.
            Button {
                chatVM.isCanvasOpen.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "square.grid.2x2")
                        .font(TonaFont.callout())
                    if !chatVM.widgets.isEmpty {
                        Text("\(chatVM.widgets.count)")
                            .font(TonaFont.mono(.caption, weight: .medium))
                            .foregroundStyle(palette.muted)
                    }
                }
                .foregroundStyle(chatVM.isCanvasOpen ? palette.ink : palette.inkSoft)
                .padding(.horizontal, 10)
                .frame(minWidth: 44, minHeight: 40, maxHeight: 40)
                .background(chatVM.isCanvasOpen ? palette.surface : Color.clear)
                .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
            }
            .accessibilityLabel(appState.t("canvas.title"))
            .accessibilityIdentifier("chat.canvasButton")
        }
        .padding(.horizontal, 8)
        .frame(height: 48)
        .background(palette.sheet)
    }

    private func messageStream(palette: TonaPalette) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                if let chat = chatVM.activeChat, !chat.messages.isEmpty {
                    LazyVStack(alignment: .leading, spacing: 20) {
                        let lastAssistantID = chat.messages.last(where: { $0.role == "assistant" })?.id
                        ForEach(chat.messages) { message in
                            ChatMessageRow(
                                message: message,
                                canvasWidgetCount: message.id == lastAssistantID ? chatVM.widgets.count : 0,
                                onOpenDocument: { docID in appState.openDocument(id: docID) },
                                onOpenNote: { path in appState.openNote(path: path) },
                                onOpenCanvas: { chatVM.isCanvasOpen = true }
                            )
                            .id(message.id)
                        }
                        if chatVM.isStreaming {
                            StreamingBubbleView(buffer: chatVM.streamBuffer)
                                .id("streaming-tail")
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: 680)
                    .frame(maxWidth: .infinity)
                } else {
                    EmptyChatWelcomeView { prompt in
                        guard appState.isHostReachable else {
                            appState.showToast(appState.t("hostOnly.notice"))
                            return
                        }
                        Task { await chatVM.sendMessage(prompt, isOnline: true) }
                    }
                    .padding(24)
                    .frame(maxWidth: 520)
                    .frame(maxWidth: .infinity)
                }
            }
            .scrollDismissesKeyboard(.interactively)
            .onTapGesture { composerFocused = false }
            .onChange(of: chatVM.activeChat?.messages.count ?? 0) { _, _ in
                if let lastID = chatVM.activeChat?.messages.last?.id {
                    withAnimation(.easeOut(duration: 0.14)) {
                        proxy.scrollTo(lastID, anchor: .bottom)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func composerBanners(online: Bool, hasErrorBanner: Bool) -> some View {
        if let errorMessage = chatVM.errorMessage, !errorMessage.isEmpty {
            InlineErrorBanner(
                message: errorMessage,
                dismissLabel: appState.t("common.dismiss"),
                accessibilityID: "chat.errorBanner",
                onDismiss: { chatVM.errorMessage = nil }
            )
            .frame(maxWidth: 712)
            .padding(.horizontal, 12)
            .padding(.top, 8)
        }
        if !online {
            HostOnlyNoticeBanner(
                message: appState.t("hostOnly.notice"),
                accessibilityID: "chat.hostOnlyBanner"
            )
            .frame(maxWidth: 712)
            .padding(.horizontal, 12)
            .padding(.top, hasErrorBanner ? 2 : 8)
        }
    }

    private func composerDock(palette: TonaPalette) -> some View {
        let online = appState.isHostReachable
        let canSend = online && !draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !chatVM.isStreaming
        let hasErrorBanner = !(chatVM.errorMessage ?? "").isEmpty
        return VStack(spacing: 6) {
            composerBanners(online: online, hasErrorBanner: hasErrorBanner)

            HStack(spacing: 4) {
                Button {
                    attachSessionGeneration = workspaceVM.currentSessionGeneration
                    showAttachSheet = true
                } label: {
                    Image(systemName: "plus")
                        .font(TonaFont.body(weight: .medium))
                        .foregroundStyle(palette.inkSoft)
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(appState.t("attach.title"))

                TextField(appState.t("chat.placeholder"), text: $draftText, axis: .vertical)
                    .lineLimit(1...4)
                    .font(TonaFont.body())
                    .foregroundStyle(palette.ink)
                    .focused($composerFocused)
                    .disabled(!online)
                    .onSubmit { sendDraft() }
                    .accessibilityIdentifier("chat.composerField")

                Button {
                    showVoiceSheet = true
                } label: {
                    Image(systemName: "mic")
                        .font(TonaFont.body(weight: .medium))
                        .foregroundStyle(online ? palette.inkSoft : palette.faint)
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(!online)
                .accessibilityLabel(appState.t("voice.listening"))

                Button(action: sendDraft) {
                    Image(systemName: "arrow.up")
                        .font(TonaFont.subheadline(weight: .semibold))
                        .foregroundStyle(canSend ? palette.ctaInk : palette.faint)
                        .frame(width: 34, height: 34)
                        .background(canSend ? palette.cta : palette.surface)
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(!canSend)
                .accessibilityLabel(appState.t("common.send"))
                .accessibilityIdentifier("chat.sendButton")
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(palette.sheet)
            .overlay(
                RoundedRectangle(cornerRadius: TonaRadius.lg, style: .continuous)
                    .stroke(composerFocused ? palette.lineStrong : palette.line, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.lg, style: .continuous))
            .shadow(color: Color.black.opacity(scheme == .dark ? 0.32 : 0.04), radius: 6, y: 2)
            .frame(maxWidth: 712)
            .padding(.horizontal, 12)
            .padding(.top, (online && !hasErrorBanner) ? 8 : 2)
            .padding(.bottom, 10)
        }
        .background(palette.sheet)
    }

    private func sendDraft() {
        guard appState.isHostReachable else { return }
        let text = draftText
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        draftText = ""
        composerFocused = false
        Task { await chatVM.sendMessage(text, isOnline: true) }
    }

    private func uploadAttachment(
        filename: String,
        data: Data,
        mimeType: String,
        openOnSuccess: Bool,
        expectedSessionGeneration: UInt64
    ) {
        guard !appState.showOnboarding, workspaceVM.currentSessionGeneration == expectedSessionGeneration else { return }
        Task {
            let outcome = await workspaceVM.uploadScannedDocument(
                filename: filename,
                pdfData: data,
                mimeType: mimeType,
                isOnline: appState.isHostReachable,
                isDemoMode: appState.isDemoMode,
                expectedSessionGeneration: expectedSessionGeneration
            )
            guard !appState.showOnboarding, workspaceVM.currentSessionGeneration == expectedSessionGeneration else { return }
            if let doc = outcome.document {
                if openOnSuccess {
                    appState.showToast(appState.t("docs.savedToast", args: ["folder": doc.folder]))
                    appState.openDocument(id: doc.id)
                } else {
                    appState.showToast(appState.t("chat.uploadedToast", args: ["name": doc.origName]))
                }
            } else if outcome.queued {
                appState.showToast(appState.t("docs.queuedToast", args: ["name": filename]))
            } else {
                appState.showToast(workspaceVM.errorMessage ?? appState.t("chat.uploadFailedToast"))
            }
        }
    }

    private static let maxImportFileBytes = 50 * 1024 * 1024

    private enum FileImportError: Error {
        case tooLarge
    }

    private func importFileOffMainActor(url: URL, expectedSessionGeneration: UInt64) {
        guard !appState.showOnboarding, workspaceVM.currentSessionGeneration == expectedSessionGeneration else { return }
        let tooLargeToast = appState.t("chat.fileTooLarge")
        let readFailedToast = appState.t("chat.fileReadFailed")
        let maxBytes = Self.maxImportFileBytes
        Task {
            do {
                let loaded: (filename: String, data: Data, mimeType: String) = try await Task.detached(
                    priority: .userInitiated
                ) {
                    let accessed = url.startAccessingSecurityScopedResource()
                    defer {
                        if accessed {
                            url.stopAccessingSecurityScopedResource()
                        }
                    }
                    let size = (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
                    if size > maxBytes {
                        throw FileImportError.tooLarge
                    }
                    let data = try Data(contentsOf: url)
                    if data.count > maxBytes {
                        throw FileImportError.tooLarge
                    }
                    return (url.lastPathComponent, data, Self.mimeType(for: url))
                }.value
                guard !appState.showOnboarding, workspaceVM.currentSessionGeneration == expectedSessionGeneration else { return }
                uploadAttachment(
                    filename: loaded.filename,
                    data: loaded.data,
                    mimeType: loaded.mimeType,
                    openOnSuccess: false,
                    expectedSessionGeneration: expectedSessionGeneration
                )
            } catch FileImportError.tooLarge {
                appState.showToast(tooLargeToast)
            } catch {
                appState.showToast(readFailedToast)
            }
        }
    }

    private nonisolated static func mimeType(for url: URL) -> String {
        if let utType = UTType(filenameExtension: url.pathExtension),
           let preferred = utType.preferredMIMEType {
            return preferred
        }
        return "application/octet-stream"
    }
}

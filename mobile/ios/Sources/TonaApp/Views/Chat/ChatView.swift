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

    @State private var draftText = ""
    @State private var showVoiceSheet = false
    @State private var showAttachSheet = false
    @State private var showDocScanner = false
    @State private var showFileImporter = false
    @FocusState private var composerFocused: Bool

    public init(isSplitLayout: Bool) {
        self.isSplitLayout = isSplitLayout
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        ZStack(alignment: .leading) {
            HStack(spacing: 0) {
                VStack(spacing: 0) {
                    topBar(palette: palette)
                    Divider().overlay(palette.lineSubtle)
                    messageStream(palette: palette)
                    composerDock(palette: palette)
                }
                .background(palette.sheet)

                if isSplitLayout && chatVM.isCanvasOpen {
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
            get: { !isSplitLayout && chatVM.isCanvasOpen },
            set: { chatVM.isCanvasOpen = $0 }
        )) {
            CanvasSheetView(isSidePane: false)
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)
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
            .presentationDetents([.medium])
        }
        .sheet(isPresented: $showAttachSheet) {
            AttachSheetView(
                onScanDocument: {
                    showAttachSheet = false
                    showDocScanner = true
                },
                onPickFile: {
                    showAttachSheet = false
                    showFileImporter = true
                },
                onPhotoSelected: { name in
                    showAttachSheet = false
                    appState.showToast(appState.t("chat.attachedToast", args: ["name": name]))
                }
            )
            .presentationDetents([.height(260)])
        }
        .fullScreenCover(isPresented: $showDocScanner) {
            DocumentScannerView(
                onCompletedPDF: { pdfData in
                    showDocScanner = false
                    Task {
                        let outcome = await workspaceVM.uploadScannedDocument(
                            filename: "scan.pdf",
                            pdfData: pdfData,
                            isOnline: appState.isHostReachable,
                            isDemoMode: appState.isDemoMode
                        )
                        if let doc = outcome.document {
                            appState.showToast(appState.t("docs.savedToast", args: ["folder": doc.folder]))
                            appState.openDocument(id: doc.id)
                        } else if outcome.queued {
                            appState.showToast(appState.t("docs.queuedToast", args: ["name": "scan.pdf"]))
                        }
                    }
                },
                onCancel: { showDocScanner = false }
            )
        }
        .fileImporter(isPresented: $showFileImporter, allowedContentTypes: [.pdf, .image, .plainText]) { result in
            if case let .success(url) = result,
               url.startAccessingSecurityScopedResource() {
                defer { url.stopAccessingSecurityScopedResource() }
                if let data = try? Data(contentsOf: url) {
                    let filename = url.lastPathComponent
                    Task {
                        let outcome = await workspaceVM.uploadScannedDocument(
                            filename: filename,
                            pdfData: data,
                            isOnline: appState.isHostReachable,
                            isDemoMode: appState.isDemoMode
                        )
                        if let doc = outcome.document {
                            appState.showToast(appState.t("chat.uploadedToast", args: ["name": doc.origName]))
                        } else if outcome.queued {
                            appState.showToast(appState.t("docs.queuedToast", args: ["name": filename]))
                        }
                    }
                }
            }
        }
    }

    private func topBar(palette: TonaPalette) -> some View {
        HStack(spacing: 4) {
            if !isSplitLayout {
                Button {
                    chatVM.isDrawerOpen.toggle()
                } label: {
                    Image(systemName: "sidebar.left")
                        .font(.system(size: 17))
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
                HStack(spacing: 8) {
                    TonaMarkView(height: 18, showWordmark: false)
                    Text(chatVM.activeModelName)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(palette.ink)
                        .lineLimit(1)
                    if appState.isDemoMode {
                        Circle().fill(palette.accent).frame(width: 7, height: 7)
                    }
                    Image(systemName: "chevron.down")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(palette.muted)
                }
                .padding(.horizontal, 6)
                .frame(height: 36)
            }
            .disabled(!appState.isHostReachable)

            Spacer(minLength: 4)

            // 1:1 Desktop symmetry: [Canvas N] on top-right; + New chat lives in Chats Drawer.
            Button {
                chatVM.isCanvasOpen.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "rectangle.righthalf.inset.filled")
                        .font(.system(size: 15))
                    if !chatVM.widgets.isEmpty {
                        Text("\(chatVM.widgets.count)")
                            .font(.system(size: 12, weight: .semibold, design: .monospaced))
                            .foregroundStyle(palette.neutralCue)
                    }
                }
                .foregroundStyle(chatVM.isCanvasOpen ? palette.ink : palette.inkSoft)
                .padding(.horizontal, 10)
                .frame(minWidth: 44, minHeight: 40, maxHeight: 40)
                .background(chatVM.isCanvasOpen ? palette.activeSoft : Color.clear)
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
                            StreamingBubbleView(text: chatVM.streamingText)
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
            .onChange(of: chatVM.activeChat?.messages.count ?? 0) { _, _ in
                if let lastID = chatVM.activeChat?.messages.last?.id {
                    withAnimation(.easeOut(duration: 0.14)) {
                        proxy.scrollTo(lastID, anchor: .bottom)
                    }
                }
            }
        }
    }

    private func composerDock(palette: TonaPalette) -> some View {
        let online = appState.isHostReachable
        return VStack(spacing: 6) {
            if !online {
                HostOnlyNoticeBanner(
                    message: appState.t("hostOnly.notice"),
                    accessibilityID: "chat.hostOnlyBanner"
                )
                .frame(maxWidth: 712)
                .padding(.horizontal, 12)
                .padding(.top, 8)
            }

            HStack(spacing: 6) {
                Button {
                    showAttachSheet = true
                } label: {
                    Image(systemName: "plus")
                        .font(.system(size: 16, weight: .medium))
                        .foregroundStyle(palette.inkSoft)
                        .frame(width: 34, height: 34)
                }
                .accessibilityLabel(appState.t("attach.title"))

                TextField(appState.t("chat.placeholder"), text: $draftText, axis: .vertical)
                    .lineLimit(1...4)
                    .font(.system(size: 16))
                    .foregroundStyle(palette.ink)
                    .focused($composerFocused)
                    .disabled(!online)
                    .onSubmit { sendDraft() }
                    .accessibilityIdentifier("chat.composerField")

                Button {
                    showVoiceSheet = true
                } label: {
                    Image(systemName: "mic")
                        .font(.system(size: 16, weight: .medium))
                        .foregroundStyle(online ? palette.inkSoft : palette.faint)
                        .frame(width: 34, height: 34)
                }
                .disabled(!online)
                .accessibilityLabel(appState.t("voice.listening"))

                Button(action: sendDraft) {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(palette.ctaInk)
                        .frame(width: 34, height: 34)
                        .background(online ? palette.cta : palette.muted.opacity(0.45))
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                }
                .disabled(!online || draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || chatVM.isStreaming)
                .accessibilityLabel(appState.t("common.send"))
                .accessibilityIdentifier("chat.sendButton")
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(palette.sheet)
            .overlay(
                RoundedRectangle(cornerRadius: TonaRadius.lg, style: .continuous)
                    .stroke(composerFocused ? palette.accent : palette.lineStrong, lineWidth: composerFocused ? 1.5 : 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.lg, style: .continuous))
            .shadow(color: Color.black.opacity(scheme == .dark ? 0.32 : 0.05), radius: 8, y: 2)
            .frame(maxWidth: 712)
            .padding(.horizontal, 12)
            .padding(.top, online ? 8 : 2)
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
}

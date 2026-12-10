// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore
import UIKit
import UniformTypeIdentifiers

public final class ShareViewController: UIViewController {
    private let sessionStore = KeychainSessionStore(
        accessGroup: KeychainSessionStore.resolvedAccessGroup()
    )
    private let stagingDirectory: URL = OfflineWorkspaceStore.defaultDirectoryURL()
        .appendingPathComponent("share-staging", isDirectory: true)
        .appendingPathComponent(UUID().uuidString, isDirectory: true)

    deinit {
        try? FileManager.default.removeItem(at: stagingDirectory)
    }

    public override func viewDidLoad() {
        super.viewDidLoad()
        ShareAttachmentStager.ensureStagingDirectory(stagingDirectory)
        let rootView = ShareSheetView(
            session: sessionStore.load(),
            sessionStore: sessionStore,
            loadPayloads: { [weak self] in
                await self?.extractAttachments() ?? ExtractionSummary(attachments: [], skippedTooLarge: 0)
            },
            onCancel: { [weak self] in
                self?.cleanupStaging()
                self?.extensionContext?.cancelRequest(
                    withError: NSError(domain: "com.tobiasnawa.tona.mobile.share", code: 0)
                )
            },
            onFinished: { [weak self] in
                self?.cleanupStaging()
                self?.extensionContext?.completeRequest(returningItems: nil, completionHandler: nil)
            }
        )
        let host = UIHostingController(rootView: rootView)
        addChild(host)
        host.view.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(host.view)
        NSLayoutConstraint.activate([
            host.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            host.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            host.view.topAnchor.constraint(equalTo: view.topAnchor),
            host.view.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
        host.didMove(toParent: self)
    }

    private func cleanupStaging() {
        try? FileManager.default.removeItem(at: stagingDirectory)
    }

    private func extractAttachments() async -> ExtractionSummary {
        guard let items = extensionContext?.inputItems as? [NSExtensionItem] else {
            return ExtractionSummary(attachments: [], skippedTooLarge: 0)
        }
        ShareAttachmentStager.ensureStagingDirectory(stagingDirectory)
        var collected: [StagedAttachment] = []
        var totalBytes = 0
        var skippedTooLarge = 0
        var index = 1

        for item in items {
            for provider in item.attachments ?? [] {
                let remaining = max(0, ShareAttachmentStager.maxAggregateBytes - totalBytes)
                guard remaining > 0 else {
                    skippedTooLarge += 1
                    continue
                }
                let outcome = await stageProvider(provider, index: index, remainingBytes: remaining)
                switch outcome {
                case let .staged(attachment):
                    collected.append(attachment)
                    totalBytes += attachment.byteCount
                    index += 1
                case .tooLarge:
                    skippedTooLarge += 1
                case .unavailable:
                    break
                }
            }
        }
        return ExtractionSummary(attachments: collected, skippedTooLarge: skippedTooLarge)
    }

    private func stageProvider(
        _ provider: NSItemProvider,
        index: Int,
        remainingBytes: Int
    ) async -> StageOutcome {
        let candidates: [(UTType, String, String, Bool)] = [
            (.pdf, "shared-document-\(index).pdf", "application/pdf", false),
            (.image, "shared-image-\(index).jpg", "image/jpeg", true),
            (.fileURL, "shared-file-\(index).bin", "application/octet-stream", false),
        ]
        for (type, fallbackName, fallbackMime, isImage) in candidates {
            guard provider.hasItemConformingToTypeIdentifier(type.identifier) else { continue }
            let fileOutcome = await loadViaFileRepresentation(
                provider: provider,
                type: type,
                fallbackName: fallbackName,
                fallbackMimeType: fallbackMime,
                isImageType: isImage,
                remainingBytes: remainingBytes
            )
            if case .unavailable = fileOutcome {
                let fallbackOutcome = await loadViaFallbackItem(
                    provider: provider,
                    type: type,
                    fallbackName: fallbackName,
                    fallbackMimeType: fallbackMime,
                    isImageType: isImage,
                    remainingBytes: remainingBytes
                )
                if case .unavailable = fallbackOutcome { continue }
                return fallbackOutcome
            }
            return fileOutcome
        }
        return .unavailable
    }

    private func loadViaFileRepresentation(
        provider: NSItemProvider,
        type: UTType,
        fallbackName: String,
        fallbackMimeType: String,
        isImageType: Bool,
        remainingBytes: Int
    ) async -> StageOutcome {
        let dir = stagingDirectory
        return await withCheckedContinuation { continuation in
            provider.loadFileRepresentation(forTypeIdentifier: type.identifier) { tempURL, _ in
                guard let tempURL else {
                    continuation.resume(returning: .unavailable)
                    return
                }
                let outcome = ShareAttachmentStager.stageFileOnDisk(
                    sourceURL: tempURL,
                    stagingDir: dir,
                    fallbackName: fallbackName,
                    fallbackMimeType: fallbackMimeType,
                    isImageType: isImageType,
                    remainingBytes: remainingBytes
                )
                continuation.resume(returning: outcome)
            }
        }
    }

    private func loadViaFallbackItem(
        provider: NSItemProvider,
        type: UTType,
        fallbackName: String,
        fallbackMimeType: String,
        isImageType: Bool,
        remainingBytes: Int
    ) async -> StageOutcome {
        let dir = stagingDirectory
        return await withCheckedContinuation { continuation in
            provider.loadItem(forTypeIdentifier: type.identifier, options: nil) { rawItem, _ in
                let outcome = autoreleasepool { () -> StageOutcome in
                    if let url = rawItem as? URL {
                        let accessed = url.startAccessingSecurityScopedResource()
                        defer {
                            if accessed { url.stopAccessingSecurityScopedResource() }
                        }
                        return ShareAttachmentStager.stageFileOnDisk(
                            sourceURL: url,
                            stagingDir: dir,
                            fallbackName: fallbackName,
                            fallbackMimeType: fallbackMimeType,
                            isImageType: isImageType,
                            remainingBytes: remainingBytes
                        )
                    }
                    if let data = rawItem as? Data {
                        return ShareAttachmentStager.stageRawDataOnDisk(
                            data: data,
                            stagingDir: dir,
                            fallbackName: fallbackName,
                            fallbackMimeType: fallbackMimeType,
                            isImageType: isImageType,
                            remainingBytes: remainingBytes
                        )
                    }
                    if let image = rawItem as? UIImage {
                        return ShareAttachmentStager.stageUIImageOnDisk(
                            image: image,
                            stagingDir: dir,
                            fallbackName: fallbackName,
                            remainingBytes: remainingBytes
                        )
                    }
                    return .unavailable
                }
                continuation.resume(returning: outcome)
            }
        }
    }
}

private struct ShareSheetView: View {
    let session: PairedSession?
    let sessionStore: SessionStoreProtocol
    let loadPayloads: () async -> ExtractionSummary
    let onCancel: () -> Void
    let onFinished: () -> Void

    private let language: AppLanguage = L10n.systemDefault()

    @State private var headline: String = L10n.t("share.loading", language: L10n.systemDefault())
    @State private var attachments: [StagedAttachment] = []
    @State private var statusMessage: String?
    @State private var isUploading = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Text(L10n.t("share.title", language: language))
                    .font(.system(.headline).weight(.semibold))
                Spacer()
                Button(L10n.t("common.cancel", language: language), action: onCancel)
                    .font(.system(.subheadline).weight(.medium))
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(headline)
                    .font(.system(.subheadline, design: .monospaced).weight(.semibold))
                    .lineLimit(1)
                if attachments.count > 1 {
                    Text(attachments.map(\.filename).joined(separator: ", "))
                        .font(.system(.caption))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
                if let session {
                    Text(L10n.t("share.hostLabel", language: language, args: [
                        "name": session.serverName,
                        "host": session.baseURL.host ?? "",
                    ]))
                    .font(.system(.footnote))
                    .foregroundStyle(.secondary)
                } else {
                    Text(L10n.t("share.pairFirst", language: language))
                        .font(.system(.footnote))
                        .foregroundStyle(.red)
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemBackground))
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

            if let statusMessage {
                Text(statusMessage)
                    .font(.system(.footnote))
                    .foregroundStyle(.secondary)
            }

            Spacer()

            Button {
                upload()
            } label: {
                HStack {
                    if isUploading { ProgressView().tint(.white) }
                    Text(L10n.t(isUploading ? "share.uploading" : "share.title", language: language))
                        .font(.system(.callout).weight(.semibold))
                }
                .frame(maxWidth: .infinity, minHeight: 44)
                .foregroundStyle(.white)
                .background(Color(red: 0.063, green: 0.165, blue: 0.263))
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
            .disabled(session == nil || attachments.isEmpty || isUploading)
        }
        .padding(20)
        .task {
            let summary = await loadPayloads()
            attachments = summary.attachments
            if summary.attachments.count == 1, let first = summary.attachments.first {
                headline = first.filename
            } else if summary.attachments.count > 1 {
                headline = L10n.count("share.filesCount", summary.attachments.count, language: language)
            } else {
                headline = L10n.t("share.noAttachment", language: language)
            }
            if summary.skippedTooLarge > 0 {
                statusMessage = L10n.t("share.fileTooLarge", language: language)
            }
        }
    }

    private func upload() {
        guard let session, !attachments.isEmpty else { return }
        isUploading = true
        statusMessage = nil
        let itemsToUpload = attachments
        Task {
            let client = TonaHTTPClient(pairedSession: session, sessionStore: sessionStore)
            var uploadedCount = 0
            var queuedCount = 0
            var lastFolder = ""
            var lastError: String?

            for item in itemsToUpload {
                do {
                    let doc = try await Self.uploadSingleStagedItem(item, using: client)
                    try? FileManager.default.removeItem(at: item.fileURL)
                    uploadedCount += 1
                    lastFolder = doc.folder
                } catch {
                    if (try? ShareInbox.enqueueFile(
                        at: item.fileURL,
                        filename: item.filename,
                        mimeType: item.mimeType
                    )) != nil {
                        try? FileManager.default.removeItem(at: item.fileURL)
                        queuedCount += 1
                    } else {
                        lastError = error.localizedDescription
                    }
                }
            }

            if queuedCount == 0 && uploadedCount > 0 {
                statusMessage = uploadedCount == 1
                    ? L10n.t("share.filedStatus", language: language, args: ["folder": lastFolder])
                    : L10n.count("share.filedManyStatus", uploadedCount, language: language)
                try? await Task.sleep(nanoseconds: 500_000_000)
                onFinished()
            } else if queuedCount > 0 {
                statusMessage = queuedCount == 1
                    ? L10n.t("share.queuedStatus", language: language)
                    : L10n.count("share.queuedManyStatus", queuedCount, language: language)
                try? await Task.sleep(nanoseconds: 700_000_000)
                onFinished()
            } else {
                statusMessage = lastError ?? L10n.t("chat.uploadFailedToast", language: language)
                isUploading = false
            }
        }
    }

    private nonisolated static func uploadSingleStagedItem(
        _ item: StagedAttachment,
        using client: TonaHTTPClient
    ) async throws -> TonaDocument {
        let data = try Data(contentsOf: item.fileURL, options: .mappedIfSafe)
        return try await client.uploadDocument(filename: item.filename, data: data)
    }
}

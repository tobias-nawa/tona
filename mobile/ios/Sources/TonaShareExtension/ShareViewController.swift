// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore
import UIKit
import UniformTypeIdentifiers

private struct SharedAttachment: Sendable {
    let filename: String
    let mimeType: String
    let data: Data
}

public final class ShareViewController: UIViewController {
    private let sessionStore = KeychainSessionStore(
        accessGroup: KeychainSessionStore.resolvedAccessGroup()
    )

    public override func viewDidLoad() {
        super.viewDidLoad()
        let rootView = ShareSheetView(
            session: sessionStore.load(),
            sessionStore: sessionStore,
            loadPayloads: { [weak self] in await self?.extractAttachments() ?? [] },
            onCancel: { [weak self] in
                self?.extensionContext?.cancelRequest(withError: NSError(domain: "com.tobiasnawa.tona.mobile.share", code: 0))
            },
            onFinished: { [weak self] in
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

    private func extractAttachments() async -> [SharedAttachment] {
        guard let items = extensionContext?.inputItems as? [NSExtensionItem] else { return [] }
        var collected: [SharedAttachment] = []
        var index = 1
        for item in items {
            for provider in item.attachments ?? [] {
                if let file = await loadItem(
                    from: provider,
                    type: .pdf,
                    fallbackName: "shared-document-\(index).pdf",
                    fallbackMimeType: "application/pdf"
                ) {
                    collected.append(file)
                    index += 1
                    continue
                }
                if let image = await loadItem(
                    from: provider,
                    type: .image,
                    fallbackName: "shared-image-\(index).jpg",
                    fallbackMimeType: "image/jpeg"
                ) {
                    collected.append(image)
                    index += 1
                    continue
                }
                if let generic = await loadItem(
                    from: provider,
                    type: .fileURL,
                    fallbackName: "shared-file-\(index).bin",
                    fallbackMimeType: "application/octet-stream"
                ) {
                    collected.append(generic)
                    index += 1
                }
            }
        }
        return collected
    }

    private func loadItem(
        from provider: NSItemProvider,
        type: UTType,
        fallbackName: String,
        fallbackMimeType: String
    ) async -> SharedAttachment? {
        guard provider.hasItemConformingToTypeIdentifier(type.identifier) else { return nil }
        return await withCheckedContinuation { continuation in
            provider.loadItem(forTypeIdentifier: type.identifier, options: nil) { rawItem, _ in
                if let url = rawItem as? URL {
                    let accessed = url.startAccessingSecurityScopedResource()
                    defer {
                        if accessed {
                            url.stopAccessingSecurityScopedResource()
                        }
                    }
                    if let data = try? Data(contentsOf: url) {
                        let resolvedMime = UTType(filenameExtension: url.pathExtension)?.preferredMIMEType ?? fallbackMimeType
                        let attachment = Self.normalizeIfNeeded(
                            filename: url.lastPathComponent,
                            mimeType: resolvedMime,
                            data: data,
                            isImageType: type == .image
                        )
                        continuation.resume(returning: attachment)
                        return
                    }
                } else if let data = rawItem as? Data {
                    let attachment = Self.normalizeIfNeeded(
                        filename: fallbackName,
                        mimeType: fallbackMimeType,
                        data: data,
                        isImageType: type == .image
                    )
                    continuation.resume(returning: attachment)
                    return
                } else if let image = rawItem as? UIImage {
                    if let jpeg = image.jpegData(compressionQuality: 0.88) {
                        continuation.resume(returning: SharedAttachment(filename: fallbackName, mimeType: "image/jpeg", data: jpeg))
                        return
                    }
                    if let png = image.pngData() {
                        let pngName = fallbackName.replacingOccurrences(of: ".jpg", with: ".png")
                        continuation.resume(returning: SharedAttachment(filename: pngName, mimeType: "image/png", data: png))
                        return
                    }
                }
                continuation.resume(returning: nil)
            }
        }
    }

    private nonisolated static func normalizeIfNeeded(
        filename: String,
        mimeType: String,
        data: Data,
        isImageType: Bool
    ) -> SharedAttachment {
        let lowerExt = URL(fileURLWithPath: filename).pathExtension.lowercased()
        let needsHEICConversion = isImageType && (lowerExt == "heic" || lowerExt == "heif" || mimeType.contains("heic") || mimeType.contains("heif"))
        if needsHEICConversion,
           let image = UIImage(data: data),
           let jpeg = image.jpegData(compressionQuality: 0.88) {
            let base = URL(fileURLWithPath: filename).deletingPathExtension().lastPathComponent
            let jpegName = base.isEmpty ? "shared-image.jpg" : "\(base).jpg"
            return SharedAttachment(filename: jpegName, mimeType: "image/jpeg", data: jpeg)
        }
        return SharedAttachment(filename: filename, mimeType: mimeType, data: data)
    }
}

private struct ShareSheetView: View {
    let session: PairedSession?
    let sessionStore: SessionStoreProtocol
    let loadPayloads: () async -> [SharedAttachment]
    let onCancel: () -> Void
    let onFinished: () -> Void

    private let language: AppLanguage = L10n.systemDefault()

    @State private var headline: String = L10n.t("share.loading", language: L10n.systemDefault())
    @State private var attachments: [SharedAttachment] = []
    @State private var statusMessage: String?
    @State private var isUploading = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Text(L10n.t("share.title", language: language))
                    .font(.system(size: 17, weight: .semibold))
                Spacer()
                Button(L10n.t("common.cancel", language: language), action: onCancel)
                    .font(.system(size: 14, weight: .medium))
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(headline)
                    .font(.system(size: 13.5, weight: .semibold, design: .monospaced))
                    .lineLimit(1)
                if attachments.count > 1 {
                    Text(attachments.map(\.filename).joined(separator: ", "))
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
                if let session {
                    Text(L10n.t("share.hostLabel", language: language, args: [
                        "name": session.serverName,
                        "host": session.baseURL.host ?? "",
                    ]))
                    .font(.system(size: 12.5))
                    .foregroundStyle(.secondary)
                } else {
                    Text(L10n.t("share.pairFirst", language: language))
                        .font(.system(size: 12.5))
                        .foregroundStyle(.red)
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemBackground))
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

            if let statusMessage {
                Text(statusMessage)
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
            }

            Spacer()

            Button {
                upload()
            } label: {
                HStack {
                    if isUploading { ProgressView().tint(.white) }
                    Text(L10n.t(isUploading ? "share.uploading" : "share.title", language: language))
                        .font(.system(size: 15, weight: .semibold))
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
            let loaded = await loadPayloads()
            attachments = loaded
            if loaded.count == 1, let first = loaded.first {
                headline = first.filename
            } else if loaded.count > 1 {
                headline = L10n.count("share.filesCount", loaded.count, language: language)
            } else {
                headline = L10n.t("share.noAttachment", language: language)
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
            let store = OfflineWorkspaceStore()
            var uploadedCount = 0
            var queuedCount = 0
            var lastFolder = ""
            var lastError: String?

            for item in itemsToUpload {
                do {
                    let doc = try await client.uploadDocument(filename: item.filename, data: item.data)
                    uploadedCount += 1
                    lastFolder = doc.folder
                } catch {
                    if (try? await store.queueUpload(filename: item.filename, mimeType: item.mimeType, data: item.data)) != nil {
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
}

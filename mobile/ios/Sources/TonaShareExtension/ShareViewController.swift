// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore
import UIKit
import UniformTypeIdentifiers

public final class ShareViewController: UIViewController {
    private let sessionStore = KeychainSessionStore()

    public override func viewDidLoad() {
        super.viewDidLoad()
        let rootView = ShareSheetView(
            session: sessionStore.load(),
            sessionStore: sessionStore,
            loadPayload: { [weak self] in await self?.extractFirstAttachment() },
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

    private func extractFirstAttachment() async -> (filename: String, data: Data)? {
        guard let items = extensionContext?.inputItems as? [NSExtensionItem] else { return nil }
        for item in items {
            for provider in item.attachments ?? [] {
                if let file = await loadItem(from: provider, type: .pdf, fallbackName: "shared-document.pdf") {
                    return file
                }
                if let image = await loadItem(from: provider, type: .image, fallbackName: "shared-image.png") {
                    return image
                }
                if let generic = await loadItem(from: provider, type: .fileURL, fallbackName: "shared-file.bin") {
                    return generic
                }
            }
        }
        return nil
    }

    private func loadItem(
        from provider: NSItemProvider,
        type: UTType,
        fallbackName: String
    ) async -> (filename: String, data: Data)? {
        guard provider.hasItemConformingToTypeIdentifier(type.identifier) else { return nil }
        return await withCheckedContinuation { continuation in
            provider.loadItem(forTypeIdentifier: type.identifier, options: nil) { rawItem, _ in
                if let url = rawItem as? URL, let data = try? Data(contentsOf: url) {
                    continuation.resume(returning: (url.lastPathComponent, data))
                } else if let data = rawItem as? Data {
                    continuation.resume(returning: (fallbackName, data))
                } else if let image = rawItem as? UIImage, let png = image.pngData() {
                    continuation.resume(returning: (fallbackName, png))
                } else {
                    continuation.resume(returning: nil)
                }
            }
        }
    }
}

private struct ShareSheetView: View {
    let session: PairedSession?
    let sessionStore: SessionStoreProtocol
    let loadPayload: () async -> (filename: String, data: Data)?
    let onCancel: () -> Void
    let onFinished: () -> Void

    private let language: AppLanguage = L10n.systemDefault()

    @State private var filename: String = L10n.t("share.loading", language: L10n.systemDefault())
    @State private var payloadData: Data?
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
                Text(filename)
                    .font(.system(size: 13.5, weight: .semibold, design: .monospaced))
                    .lineLimit(1)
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
            .disabled(session == nil || payloadData == nil || isUploading)
        }
        .padding(20)
        .task {
            if let item = await loadPayload() {
                filename = item.filename
                payloadData = item.data
            } else {
                filename = L10n.t("share.noAttachment", language: language)
            }
        }
    }

    private func upload() {
        guard let session, let data = payloadData else { return }
        isUploading = true
        statusMessage = nil
        Task {
            do {
                let client = TonaHTTPClient(pairedSession: session, sessionStore: sessionStore)
                let doc = try await client.uploadDocument(filename: filename, data: data)
                statusMessage = L10n.t("share.filedStatus", language: language, args: ["folder": doc.folder])
                try? await Task.sleep(nanoseconds: 500_000_000)
                onFinished()
            } catch {
                // Queue locally into OfflineWorkspaceStore when host is unreachable on LAN/VPN.
                let store = OfflineWorkspaceStore()
                if (try? await store.queueUpload(filename: filename, data: data)) != nil {
                    statusMessage = L10n.t("share.queuedStatus", language: language)
                    try? await Task.sleep(nanoseconds: 700_000_000)
                    onFinished()
                } else {
                    statusMessage = error.localizedDescription
                    isUploading = false
                }
            }
        }
    }
}

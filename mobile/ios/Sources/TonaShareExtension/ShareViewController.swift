// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import LocalAuthentication
import SwiftUI
import TonaCore
import UIKit
import UniformTypeIdentifiers

public final class ShareViewController: UIViewController {
    private let sessionStore = KeychainSessionStore(accessGroup: nil)
    private let stagingDirectory: URL = OfflineWorkspaceStore.shareStagingDirectoryURL()
        .appendingPathComponent(UUID().uuidString, isDirectory: true)

    deinit {
        try? FileManager.default.removeItem(at: stagingDirectory)
    }

    public override func viewDidLoad() {
        super.viewDidLoad()
        OfflineWorkspaceStore.pruneStaleShareStaging(excluding: stagingDirectory)
        ShareAttachmentStager.ensureStagingDirectory(stagingDirectory)
        let rootView = ShareSheetView(
            requireBiometrics: AppLockPolicy.isBiometricsRequiredForExtension(),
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
    let requireBiometrics: Bool
    let sessionStore: SessionStoreProtocol
    let loadPayloads: () async -> ExtractionSummary
    let onCancel: () -> Void
    let onFinished: () -> Void

    private let language: AppLanguage = L10n.systemDefault()

    @State private var isUnlocked: Bool
    @State private var isAuthenticating = false
    @State private var authError: String?
    @State private var session: PairedSession?
    @State private var hasLoaded = false
    @State private var headline: String = L10n.t("share.loading", language: L10n.systemDefault())
    @State private var attachments: [StagedAttachment] = []
    @State private var statusMessage: String?
    @State private var isUploading = false
    @State private var hasAttemptedUpload = false

    init(
        requireBiometrics: Bool,
        sessionStore: SessionStoreProtocol,
        loadPayloads: @escaping () async -> ExtractionSummary,
        onCancel: @escaping () -> Void,
        onFinished: @escaping () -> Void
    ) {
        self.requireBiometrics = requireBiometrics
        self.sessionStore = sessionStore
        self.loadPayloads = loadPayloads
        self.onCancel = onCancel
        self.onFinished = onFinished
        self._isUnlocked = State(initialValue: !requireBiometrics)
    }

    var body: some View {
        Group {
            if isUnlocked {
                uploadContentView
            } else {
                lockedView
            }
        }
        .padding(20)
        .task {
            if !isUnlocked {
                await authenticate()
            }
        }
        .task(id: isUnlocked) {
            await loadIfUnlocked()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSNotification.Name.NSExtensionHostDidEnterBackground)) { _ in
            if requireBiometrics {
                isUnlocked = false
                authError = nil
            }
        }
    }

    private var lockedView: some View {
        let unlockTitle = Self.biometricUnlockTitle(language: language)
        return VStack(spacing: 16) {
            HStack {
                Text(L10n.t("share.title", language: language))
                    .font(.system(.headline).weight(.semibold))
                Spacer()
                Button(L10n.t("common.cancel", language: language), action: onCancel)
                    .font(.system(.subheadline).weight(.medium))
            }
            Spacer()
            Image(systemName: "lock.fill")
                .font(.system(size: 32, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(L10n.t("lock.title", language: language))
                .font(.system(.headline).weight(.semibold))
            if let authError, !authError.isEmpty {
                Text(authError)
                    .font(.system(.footnote))
                    .foregroundStyle(.red)
                    .multilineTextAlignment(.center)
            }
            Spacer()
            Button {
                Task { await authenticate() }
            } label: {
                HStack {
                    if isAuthenticating { ProgressView().tint(.white) }
                    Text(unlockTitle)
                        .font(.system(.callout).weight(.semibold))
                }
                .frame(maxWidth: .infinity, minHeight: 44)
                .foregroundStyle(.white)
                .background(Color(red: 0.063, green: 0.165, blue: 0.263))
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
            .disabled(isAuthenticating)
        }
    }

    private var uploadContentView: some View {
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
                if hasAttemptedUpload && attachments.isEmpty { onFinished() } else { upload() }
            } label: {
                HStack {
                    if isUploading { ProgressView().tint(.white) }
                    Text(primaryButtonTitle)
                        .font(.system(.callout).weight(.semibold))
                }
                .frame(maxWidth: .infinity, minHeight: 44)
                .foregroundStyle(.white)
                .background(Color(red: 0.063, green: 0.165, blue: 0.263))
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
            .disabled(isUploading || (!attachments.isEmpty && session == nil) || (attachments.isEmpty && !hasAttemptedUpload))
        }
    }

    private var primaryButtonTitle: String {
        if isUploading { return L10n.t("share.uploading", language: language) }
        if hasAttemptedUpload && attachments.isEmpty { return L10n.t("common.close", language: language) }
        return L10n.t("share.title", language: language)
    }

    private func loadIfUnlocked() async {
        guard isUnlocked, !hasLoaded else { return }
        hasLoaded = true
        session = sessionStore.load()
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

    private func authenticate() async {
        guard !isUnlocked, !isAuthenticating else { return }
        isAuthenticating = true
        authError = nil
        let reason = Self.biometricUnlockTitle(language: language)
        let result = await Self.evaluateOwnerAuthentication(reason: reason)
        isAuthenticating = false
        if result.unlocked {
            authError = nil
            isUnlocked = true
        } else {
            authError = result.errorMessage
        }
    }

    private nonisolated static func biometricUnlockTitle(language: AppLanguage) -> String {
        let context = LAContext()
        var error: NSError?
        if context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: &error) {
            switch context.biometryType {
            case .faceID: return L10n.t("lock.unlock", language: language)
            case .touchID: return L10n.t("lock.unlockTouchId", language: language)
            default: break
            }
        }
        return L10n.t("lock.unlockPasscode", language: language)
    }

    private nonisolated static func evaluateOwnerAuthentication(
        reason: String
    ) async -> (unlocked: Bool, errorMessage: String?) {
        let context = LAContext()
        var error: NSError?
        guard context.canEvaluatePolicy(.deviceOwnerAuthentication, error: &error) else {
            if let laError = error as? LAError, laError.code == .passcodeNotSet {
                return (true, nil)
            }
            return (false, error?.localizedDescription)
        }
        do {
            let ok = try await context.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: reason)
            return (ok, nil)
        } catch let laError as LAError where laError.code == .passcodeNotSet {
            return (true, nil)
        } catch {
            return (false, error.localizedDescription)
        }
    }

    private func upload() {
        guard isUnlocked, let session, !attachments.isEmpty else { return }
        isUploading = true
        statusMessage = nil
        let batchItems = attachments.map { ShareUploadBatchItem(fileURL: $0.fileURL, filename: $0.filename, mimeType: $0.mimeType) }
        let unauthorizedMessage = L10n.t("error.pairing.unverifiedSession", language: language)
        Task {
            let client = TonaHTTPClient(pairedSession: session, sessionStore: sessionStore)
            defer { client.detach() }
            let summary = await ShareUploadPolicy.processBatch(
                items: batchItems,
                unauthorizedMessage: unauthorizedMessage,
                sessionStore: sessionStore,
                expectedSession: session
            ) { item in
                try await Self.uploadSingleStagedItem(item, using: client)
            }

            hasAttemptedUpload = true
            if summary.authRevoked {
                self.session = nil
                attachments = []
                statusMessage = summary.lastError ?? unauthorizedMessage
                isUploading = false
            } else if summary.queuedCount == 0 && summary.uploadedCount > 0 && summary.lastError == nil {
                attachments = []
                statusMessage = summary.uploadedCount == 1
                    ? L10n.t("share.filedStatus", language: language, args: ["folder": summary.lastFolder])
                    : L10n.count("share.filedManyStatus", summary.uploadedCount, language: language)
                try? await Task.sleep(nanoseconds: 500_000_000)
                onFinished()
            } else if summary.queuedCount > 0 {
                attachments = ShareUploadPolicy.remainingItems(attachments, fileURL: \.fileURL)
                statusMessage = summary.queuedCount == 1
                    ? L10n.t("share.queuedStatus", language: language)
                    : L10n.count("share.queuedManyStatus", summary.queuedCount, language: language)
                try? await Task.sleep(nanoseconds: 700_000_000)
                onFinished()
            } else {
                attachments = ShareUploadPolicy.remainingItems(attachments, fileURL: \.fileURL)
                statusMessage = summary.lastError ?? L10n.t("chat.uploadFailedToast", language: language)
                isUploading = false
            }
        }
    }

    private nonisolated static func uploadSingleStagedItem(_ item: ShareUploadBatchItem, using client: TonaHTTPClient) async throws -> TonaDocument {
        let data = try Data(contentsOf: item.fileURL, options: .mappedIfSafe)
        return try await client.uploadDocument(filename: item.filename, data: data)
    }
}

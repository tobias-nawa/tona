// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import ImageIO
import PhotosUI
import SwiftUI
import UIKit
import UniformTypeIdentifiers

public struct AttachSheetView: View {
    public let onScanDocument: () -> Void
    public let onPickFile: () -> Void
    public let onPhotoLoaded: (String, Data, String) -> Void
    public let onPhotoError: (String) -> Void

    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme
    @State private var selectedPhoto: PhotosPickerItem?
    @State private var isLoadingPhoto = false
    @State private var photoLoadTask: Task<Void, Never>?

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(appState.t("attach.title"))
                    .font(TonaFont.headline())
                    .foregroundStyle(palette.ink)
                Spacer()
                if isLoadingPhoto {
                    ProgressView()
                        .scaleEffect(0.85)
                        .padding(.trailing, 8)
                }
                Button(appState.t("common.close")) { dismiss() }
                    .font(TonaFont.subheadline(weight: .medium))
                    .foregroundStyle(palette.muted)
                    .disabled(isLoadingPhoto)
            }

            Divider().overlay(palette.lineSubtle)

            Button(action: onScanDocument) {
                rowContent(title: appState.t("attach.scan"), icon: "doc.viewfinder", palette: palette)
            }
            .buttonStyle(.plain)
            .disabled(isLoadingPhoto)

            Divider().overlay(palette.lineSubtle)

            let photoLabel = appState.t("attach.photo")
            PhotosPicker(selection: $selectedPhoto, matching: .images) {
                rowContent(title: photoLabel, icon: "photo", palette: palette)
            }
            .buttonStyle(.plain)
            .disabled(isLoadingPhoto)

            Divider().overlay(palette.lineSubtle)

            Button(action: onPickFile) {
                rowContent(title: appState.t("attach.file"), icon: "folder", palette: palette)
            }
            .buttonStyle(.plain)
            .disabled(isLoadingPhoto)
        }
        .padding(20)
        .background(palette.sheet.ignoresSafeArea())
        .onChange(of: selectedPhoto) { _, newValue in
            guard let item = newValue else { return }
            selectedPhoto = nil
            loadPhoto(item)
        }
        .onChange(of: appState.showOnboarding) { _, onboarding in
            if onboarding {
                cancelPhotoLoad()
            }
        }
        .onDisappear {
            cancelPhotoLoad()
        }
    }

    private func cancelPhotoLoad() {
        photoLoadTask?.cancel()
        photoLoadTask = nil
        isLoadingPhoto = false
    }

    private func loadPhoto(_ item: PhotosPickerItem) {
        photoLoadTask?.cancel()
        isLoadingPhoto = true
        let fallbackError = appState.t("chat.photoLoadFailed")
        photoLoadTask = Task {
            defer {
                if !Task.isCancelled {
                    isLoadingPhoto = false
                    photoLoadTask = nil
                }
            }
            do {
                guard let rawData = try await item.loadTransferable(type: Data.self),
                      !rawData.isEmpty else {
                    guard !Task.isCancelled, !appState.showOnboarding else { return }
                    onPhotoError(fallbackError)
                    return
                }
                guard !Task.isCancelled, !appState.showOnboarding else { return }
                let stamp = Int(Date().timeIntervalSince1970)
                let encoded = await Task.detached(priority: .userInitiated) {
                    Self.transcodePhotoToStandardFormat(rawData: rawData, stamp: stamp)
                }.value
                guard !Task.isCancelled, !appState.showOnboarding else { return }
                if let encoded {
                    onPhotoLoaded(encoded.filename, encoded.data, encoded.mimeType)
                } else {
                    onPhotoError(fallbackError)
                }
            } catch {
                guard !Task.isCancelled, !appState.showOnboarding else { return }
                onPhotoError(fallbackError)
            }
        }
    }

    private nonisolated static func transcodePhotoToStandardFormat(
        rawData: Data,
        stamp: Int
    ) -> (filename: String, data: Data, mimeType: String)? {
        autoreleasepool {
            let sourceOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
            if let source = CGImageSourceCreateWithData(rawData as CFData, sourceOptions as CFDictionary) {
                let thumbOptions: [CFString: Any] = [
                    kCGImageSourceCreateThumbnailFromImageAlways: true,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceShouldCacheImmediately: true,
                    kCGImageSourceShouldCache: false,
                    kCGImageSourceThumbnailMaxPixelSize: 2560,
                ]
                let outData = NSMutableData()
                if let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbOptions as CFDictionary),
                   let dest = CGImageDestinationCreateWithData(
                       outData as CFMutableData,
                       UTType.jpeg.identifier as CFString,
                       1,
                       nil
                   ) {
                    let props: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: 0.88]
                    CGImageDestinationAddImage(dest, cgImage, props as CFDictionary)
                    if CGImageDestinationFinalize(dest), outData.length > 0 {
                        return ("photo-\(stamp).jpg", outData as Data, "image/jpeg")
                    }
                }
            }
            if let image = UIImage(data: rawData) {
                if let jpeg = image.jpegData(compressionQuality: 0.88) {
                    return ("photo-\(stamp).jpg", jpeg, "image/jpeg")
                }
                if let png = image.pngData() {
                    return ("photo-\(stamp).png", png, "image/png")
                }
            }
            return nil
        }
    }

    private func rowContent(title: String, icon: String, palette: TonaPalette) -> some View {
        HStack {
            Text(title)
                .font(TonaFont.callout())
                .foregroundStyle(palette.inkBody)
            Spacer()
            Image(systemName: icon)
                .font(TonaFont.body())
                .foregroundStyle(palette.inkSoft)
        }
        .frame(minHeight: 44)
        .contentShape(Rectangle())
    }
}

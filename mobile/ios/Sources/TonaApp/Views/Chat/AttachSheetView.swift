// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import PhotosUI
import SwiftUI
import UIKit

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

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(appState.t("attach.title"))
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(palette.ink)
                Spacer()
                if isLoadingPhoto {
                    ProgressView()
                        .scaleEffect(0.85)
                        .padding(.trailing, 8)
                }
                Button(appState.t("common.close")) { dismiss() }
                    .font(.system(size: 13.5, weight: .medium))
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
    }

    private func loadPhoto(_ item: PhotosPickerItem) {
        isLoadingPhoto = true
        let fallbackError = appState.t("chat.photoLoadFailed")
        Task {
            do {
                guard let rawData = try await item.loadTransferable(type: Data.self),
                      !rawData.isEmpty else {
                    isLoadingPhoto = false
                    onPhotoError(fallbackError)
                    return
                }
                let stamp = Int(Date().timeIntervalSince1970)
                // Re-encode via UIImage so HEIC/HEIF camera photos become standard JPEG/PNG for Linux servers.
                if let image = UIImage(data: rawData) {
                    if let jpeg = image.jpegData(compressionQuality: 0.88) {
                        isLoadingPhoto = false
                        onPhotoLoaded("photo-\(stamp).jpg", jpeg, "image/jpeg")
                        return
                    }
                    if let png = image.pngData() {
                        isLoadingPhoto = false
                        onPhotoLoaded("photo-\(stamp).png", png, "image/png")
                        return
                    }
                }
                isLoadingPhoto = false
                onPhotoError(fallbackError)
            } catch {
                isLoadingPhoto = false
                onPhotoError(fallbackError)
            }
        }
    }

    private func rowContent(title: String, icon: String, palette: TonaPalette) -> some View {
        HStack {
            Text(title)
                .font(.system(size: 14.5))
                .foregroundStyle(palette.inkBody)
            Spacer()
            Image(systemName: icon)
                .font(.system(size: 16))
                .foregroundStyle(palette.inkSoft)
        }
        .frame(minHeight: 44)
        .contentShape(Rectangle())
    }
}

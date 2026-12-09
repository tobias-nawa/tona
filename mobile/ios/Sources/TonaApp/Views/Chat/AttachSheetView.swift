// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import PhotosUI
import SwiftUI

public struct AttachSheetView: View {
    public let onScanDocument: () -> Void
    public let onPickFile: () -> Void
    public let onPhotoSelected: (String) -> Void

    @EnvironmentObject private var appState: AppState
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme
    @State private var selectedPhoto: PhotosPickerItem?

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(appState.t("attach.title"))
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(palette.ink)
                Spacer()
                Button(appState.t("common.close")) { dismiss() }
                    .font(.system(size: 13.5, weight: .medium))
                    .foregroundStyle(palette.muted)
            }

            Divider().overlay(palette.lineSubtle)

            Button(action: onScanDocument) {
                rowContent(title: appState.t("attach.scan"), icon: "doc.viewfinder", palette: palette)
            }
            .buttonStyle(.plain)

            Divider().overlay(palette.lineSubtle)

            let photoLabel = appState.t("attach.photo")
            PhotosPicker(selection: $selectedPhoto, matching: .images) {
                rowContent(title: photoLabel, icon: "photo", palette: palette)
            }
            .buttonStyle(.plain)

            Divider().overlay(palette.lineSubtle)

            Button(action: onPickFile) {
                rowContent(title: appState.t("attach.file"), icon: "folder", palette: palette)
            }
            .buttonStyle(.plain)
        }
        .padding(20)
        .background(palette.sheet.ignoresSafeArea())
        .onChange(of: selectedPhoto) { _, newValue in
            if newValue != nil {
                onPhotoSelected("photo.jpg")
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

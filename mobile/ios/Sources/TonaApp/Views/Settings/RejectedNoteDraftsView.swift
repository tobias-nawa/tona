// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore
#if canImport(UIKit)
import UIKit
#endif

/// Lists note edits the host rejected so the only copy of the text can be copied before it is discarded.
struct RejectedNoteDraftsView: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme
    @State private var drafts: [RejectedSyncOp] = []

    var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(alignment: .leading, spacing: 8) {
            if !drafts.isEmpty {
                Text(appState.t("sync.draftsTitle"))
                    .font(TonaFont.callout(weight: .medium))
                    .foregroundStyle(palette.ink)
                Text(appState.t("sync.draftsHint"))
                    .font(TonaFont.caption())
                    .foregroundStyle(palette.muted)
                ForEach(drafts) { draft in
                    draftRow(draft, palette: palette)
                }
            }
        }
        .padding(.vertical, drafts.isEmpty ? 0 : 12)
        .task(id: appState.syncSnapshot.rejectedOpsCount) { await reload() }
    }

    private func draftRow(_ draft: RejectedSyncOp, palette: TonaPalette) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(draft.entityID)
                .font(TonaFont.mono(.caption))
                .foregroundStyle(palette.ink)
            Text(draft.reason)
                .font(TonaFont.caption())
                .foregroundStyle(palette.muted)
            HStack(spacing: 16) {
                Button(appState.t("sync.draftCopy")) {
                    #if canImport(UIKit)
                    UIPasteboard.general.string = draft.draftText
                    #endif
                }
                Button(appState.t("sync.draftDiscard"), role: .destructive) {
                    Task {
                        try? await appState.offlineStore.removeRejectedOp(opID: draft.opID)
                        await reload()
                    }
                }
            }
            .font(TonaFont.subheadline(weight: .semibold))
        }
    }

    private func reload() async {
        let rejected = await appState.offlineStore.rejectedOps()
        drafts = rejected.filter { $0.kind == .noteSave && ($0.draftText?.isEmpty == false) }
    }
}

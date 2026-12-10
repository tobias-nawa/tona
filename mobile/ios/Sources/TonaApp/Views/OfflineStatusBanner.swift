// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

/// Subtle WCAG-compliant offline & sync status banner across Phone and iPad layouts.
public struct OfflineStatusBanner: View {
    public let snapshot: SyncSnapshot
    public let onSyncNow: () -> Void

    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme

    public init(snapshot: SyncSnapshot, onSyncNow: @escaping () -> Void) {
        self.snapshot = snapshot
        self.onSyncNow = onSyncNow
    }

    public static func shouldDisplay(snapshot: SyncSnapshot) -> Bool {
        if !snapshot.isOnline { return true }
        if snapshot.pendingCount > 0 { return true }
        switch snapshot.syncState {
        case .syncing, .error, .offline:
            return true
        case .synced:
            return false
        }
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        HStack(spacing: 8) {
            Capsule()
                .fill(accentBarColor(palette: palette))
                .frame(width: 3, height: 18)

            statusIcon(palette: palette)

            Text(statusText)
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(palette.inkSoft)
                .lineLimit(1)
                .accessibilityIdentifier("offline.banner.status")

            Spacer(minLength: 6)

            if snapshot.isOnline && snapshot.syncState != .syncing {
                Button(actionTitle, action: onSyncNow)
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(palette.accent)
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("offline.banner.syncNow")
            }
        }
        .padding(.leading, 8)
        .padding(.trailing, 12)
        .padding(.vertical, 8)
        .fixedSize(horizontal: false, vertical: true)
        .background(palette.surface)
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
        .padding(.horizontal, 16)
        .padding(.bottom, 6)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("offline.banner")
    }

    @ViewBuilder
    private func statusIcon(palette: TonaPalette) -> some View {
        switch snapshot.syncState {
        case .syncing:
            ProgressView()
                .scaleEffect(0.75)
        case .offline:
            Image(systemName: "wifi.slash")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(palette.inkSoft)
        case .error:
            Image(systemName: "exclamationmark.triangle")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(palette.danger)
        case .synced:
            Image(systemName: "arrow.triangle.2.circlepath")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(palette.accent)
        }
    }

    private func accentBarColor(palette: TonaPalette) -> Color {
        switch snapshot.syncState {
        case .error: return palette.danger
        case .offline: return palette.neutralCue
        case .syncing, .synced: return palette.accent
        }
    }

    private var statusText: String {
        switch snapshot.syncState {
        case .syncing:
            return appState.t("sync.syncing")
        case let .offline(pending):
            if pending == 0 {
                return appState.t("sync.offlineNoPending")
            }
            if pending == 1 {
                return appState.t("sync.offlinePendingOne")
            }
            return appState.tf("sync.offlinePendingMany", count: pending)
        case let .error(message):
            return appState.t("sync.error", args: ["message": message])
        case .synced:
            if snapshot.pendingCount == 1 {
                return appState.t("sync.onlinePendingOne")
            }
            return appState.tf("sync.onlinePendingMany", count: snapshot.pendingCount)
        }
    }

    private var actionTitle: String {
        if case .error = snapshot.syncState {
            return appState.t("sync.retry")
        }
        return appState.t("sync.syncNow")
    }
}

/// Calm inline explanation shown where a host-only AI or OCR action is disabled offline.
public struct HostOnlyNoticeBanner: View {
    public let message: String
    public let accessibilityID: String

    @Environment(\.colorScheme) private var scheme

    public init(message: String, accessibilityID: String = "hostOnly.banner") {
        self.message = message
        self.accessibilityID = accessibilityID
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        HStack(spacing: 8) {
            Image(systemName: "wifi.slash")
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(palette.muted)
            Text(message)
                .font(.system(size: 12.5))
                .foregroundStyle(palette.inkSoft)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 4)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .background(palette.surface)
        .overlay(
            RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                .stroke(palette.line, lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier(accessibilityID)
    }
}

/// Lossless note conflict copy banner surfaced when concurrent offline edits occur.
public struct NoteConflictBanner: View {
    public let notice: NoteConflictNotice
    public let onOpenCopy: () -> Void
    public let onDismiss: () -> Void

    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme

    public init(
        notice: NoteConflictNotice,
        onOpenCopy: @escaping () -> Void,
        onDismiss: @escaping () -> Void
    ) {
        self.notice = notice
        self.onOpenCopy = onOpenCopy
        self.onDismiss = onDismiss
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: "doc.on.doc")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(palette.accent)
                Text(appState.t("notes.conflictTitle"))
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(palette.ink)
                Spacer()
            }
            Text(appState.t("notes.conflictBody", args: ["path": notice.conflictCopyPath]))
                .font(.system(size: 12.5))
                .foregroundStyle(palette.inkSoft)
            HStack(spacing: 12) {
                Button(appState.t("notes.openConflictCopy"), action: onOpenCopy)
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(palette.accent)
                    .buttonStyle(.plain)
                Button(appState.t("common.dismiss"), action: onDismiss)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(palette.muted)
                    .buttonStyle(.plain)
            }
        }
        .padding(12)
        .background(palette.surface)
        .overlay(
            RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                .stroke(palette.accent.opacity(0.45), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("note.conflictBanner")
    }
}

/// Calm inline banner surfacing host/app API version mismatches or degraded capabilities.
public struct CompatibilityStatusBanner: View {
    public let status: CompatibilityStatus
    public let onDismiss: (() -> Void)?

    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme

    public init(status: CompatibilityStatus, onDismiss: (() -> Void)? = nil) {
        self.status = status
        self.onDismiss = onDismiss
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: iconName)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(isBlocking ? palette.danger : palette.muted)
                Text(messageText)
                    .font(.system(size: 12.5))
                    .foregroundStyle(palette.inkSoft)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 6)
                if !isBlocking, let onDismiss {
                    Button(appState.t("common.dismiss"), action: onDismiss)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(palette.muted)
                        .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
            .background(palette.surface)
            Divider().overlay(palette.lineSubtle)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compatibility.banner")
    }

    private var isBlocking: Bool {
        if case .appUpdateRequired = status { return true }
        return false
    }

    private var iconName: String {
        switch status {
        case .appUpdateRequired: return "exclamationmark.triangle"
        case .serverUpdateRequired: return "arrow.triangle.2.circlepath"
        case .degraded, .compatible: return "info.circle"
        }
    }

    private var messageText: String {
        switch status {
        case .compatible:
            return ""
        case let .appUpdateRequired(minClientAPI):
            return appState.tf("compat.appUpdateRequired", count: minClientAPI)
        case let .serverUpdateRequired(serverVersion, _):
            if let version = serverVersion, !version.isEmpty {
                return appState.t("compat.serverUpdateRequiredVersion", args: ["version": version])
            }
            return appState.t("compat.serverUpdateRequired")
        case let .degraded(missing):
            let caps = missing.sorted().joined(separator: ", ")
            return appState.t("compat.degraded", args: ["caps": caps])
        }
    }
}

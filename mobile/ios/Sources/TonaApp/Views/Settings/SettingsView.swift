// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct SettingsView: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    sectionTitle(appState.t("settings.server"), palette: palette)
                    serverStatusRow(palette: palette)
                    Divider().overlay(palette.lineSubtle)

                    Button {
                        appState.showOnboarding = true
                    } label: {
                        HStack {
                            Text(appState.t("settings.switchServer"))
                                .font(.system(size: 14.5, weight: .medium))
                                .foregroundStyle(palette.accent)
                            Spacer()
                            Image(systemName: "chevron.right")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(palette.faint)
                        }
                        .frame(minHeight: 52)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    Divider().overlay(palette.lineSubtle)

                    syncSection(palette: palette)

                    sectionTitle(appState.t("settings.security"), palette: palette)

                    HStack {
                        Text(appState.t("settings.faceId"))
                            .font(.system(size: 14.5, weight: .medium))
                            .foregroundStyle(palette.ink)
                        Spacer()
                        Toggle(appState.t("settings.faceId"), isOn: $appState.requireBiometrics)
                            .labelsHidden()
                            .tint(palette.accent)
                            .accessibilityIdentifier("settings.faceIdToggle")
                    }
                    .frame(minHeight: 52)
                    Divider().overlay(palette.lineSubtle)

                    Button {
                        Task { await appState.signOut(revokeAll: false) }
                    } label: {
                        HStack {
                            Text(appState.t("settings.signOut"))
                                .font(.system(size: 14.5, weight: .medium))
                                .foregroundStyle(palette.danger)
                            Spacer()
                        }
                        .frame(minHeight: 52)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    Divider().overlay(palette.lineSubtle)

                    if !appState.isDemoMode {
                        Button {
                            Task { await appState.signOut(revokeAll: true) }
                        } label: {
                            HStack {
                                Text(appState.t("settings.revokeAll"))
                                    .font(.system(size: 14.5, weight: .medium))
                                    .foregroundStyle(palette.danger)
                                Spacer()
                            }
                            .frame(minHeight: 52)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        Divider().overlay(palette.lineSubtle)
                    }

                    sectionTitle(appState.t("settings.preferences"), palette: palette)

                    HStack {
                        Text(appState.t("settings.language"))
                            .font(.system(size: 14.5, weight: .medium))
                            .foregroundStyle(palette.ink)
                        Spacer()
                        TonaSegmentedControl(
                            items: AppLanguage.allCases,
                            selection: $appState.language,
                            idPrefix: "settings.language",
                            label: \.displayName
                        )
                        .frame(width: 170)
                    }
                    .frame(minHeight: 54)
                    Divider().overlay(palette.lineSubtle)

                    HStack {
                        Text(appState.t("settings.appearance"))
                            .font(.system(size: 14.5, weight: .medium))
                            .foregroundStyle(palette.ink)
                        Spacer()
                        TonaSegmentedControl(
                            items: AppAppearance.allCases,
                            selection: $appState.appearance,
                            idPrefix: "settings.appearance"
                        ) { mode in
                            switch mode {
                            case .system: return appState.t("settings.system")
                            case .light: return appState.t("settings.light")
                            case .dark: return appState.t("settings.dark")
                            }
                        }
                        .frame(width: 224)
                    }
                    .frame(minHeight: 54)
                    Divider().overlay(palette.lineSubtle)

                    Text(appState.t("settings.footer"))
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(palette.faint)
                        .frame(maxWidth: .infinity)
                        .padding(.top, 28)
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 32)
                .frame(maxWidth: 600)
                .frame(maxWidth: .infinity)
            }
            .background(palette.sheet.ignoresSafeArea())
            .navigationTitle(appState.t("settings.heading"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Text(appState.t("settings.heading"))
                        .font(.system(size: 20, weight: .semibold))
                        .foregroundStyle(palette.ink)
                }
            }
        }
    }

    private func syncSection(palette: TonaPalette) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            sectionTitle(appState.t("sync.sectionTitle"), palette: palette)

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(appState.t("sync.offlineMode"))
                        .font(.system(size: 14.5, weight: .medium))
                        .foregroundStyle(palette.ink)
                    Text(appState.t("sync.offlineModeHint"))
                        .font(.system(size: 12))
                        .foregroundStyle(palette.muted)
                }
                Spacer()
                Toggle(
                    appState.t("sync.offlineMode"),
                    isOn: Binding(
                        get: { appState.isManualOffline },
                        set: { next in Task { await appState.setManualOffline(next) } }
                    )
                )
                .labelsHidden()
                .tint(palette.accent)
                .accessibilityIdentifier("settings.offlineModeToggle")
            }
            .frame(minHeight: 56)
            Divider().overlay(palette.lineSubtle)

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(syncStatusSummary)
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(palette.ink)
                        .accessibilityIdentifier("settings.syncStatusLabel")
                    Text(lastSyncSummary)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(palette.muted)
                }
                Spacer()
                Button(appState.t("sync.syncNow")) {
                    Task { await appState.syncNow() }
                }
                .font(.system(size: 13.5, weight: .semibold))
                .foregroundStyle(appState.isHostReachable ? palette.accent : palette.faint)
                .buttonStyle(.plain)
                .disabled(!appState.isHostReachable || appState.syncSnapshot.syncState == .syncing)
                .accessibilityIdentifier("settings.syncNowButton")
            }
            .frame(minHeight: 54)
            Divider().overlay(palette.lineSubtle)
        }
    }

    private var syncStatusSummary: String {
        switch appState.syncSnapshot.syncState {
        case .synced:
            return appState.t("sync.synced")
        case .syncing:
            return appState.t("sync.syncing")
        case let .offline(pending):
            if pending == 0 { return appState.t("sync.offlineNoPending") }
            if pending == 1 { return appState.t("sync.offlinePendingOne") }
            return appState.tf("sync.offlinePendingMany", count: pending)
        case let .error(msg):
            return appState.t("sync.error", args: ["message": msg])
        }
    }

    private var lastSyncSummary: String {
        guard let last = appState.syncSnapshot.lastSyncDate else {
            return appState.t("sync.neverSynced")
        }
        let formatted = last.formatted(date: .omitted, time: .shortened)
        return appState.t("sync.lastSynced", args: ["time": formatted])
    }

    private func sectionTitle(_ title: String, palette: TonaPalette) -> some View {
        Text(title)
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(palette.muted)
            .padding(.top, 18)
            .padding(.bottom, 6)
    }

    private func serverStatusRow(palette: TonaPalette) -> some View {
        let ep = appState.serverEndpoint
        let statusKey: String
        switch ep.transport {
        case .demo: statusKey = "settings.connectedDemo"
        case .https: statusKey = "settings.connectedHttps"
        case .lan: statusKey = "settings.connectedLan"
        }
        return VStack(alignment: .leading, spacing: 3) {
            Text(ep.name)
                .font(.system(size: 14.5, weight: .medium))
                .foregroundStyle(palette.ink)
            Text("\(ep.hostDisplay) \u{00B7} \(appState.t(statusKey))")
                .font(.system(size: 12, design: .monospaced))
                .foregroundStyle(palette.muted)
            if !appState.isDemoMode {
                if let info = appState.serverDevicesInfo, info.apiVersion > 0 {
                    let apiLabel = appState.tf("compat.hostApiVersion", count: info.apiVersion)
                    let suffix = appState.hasPersistentDeviceToken
                        ? " \u{00B7} \(appState.t("compat.persistentDevice"))"
                        : ""
                    Text("\(apiLabel)\(suffix)")
                        .font(.system(size: 11.5))
                        .foregroundStyle(palette.muted)
                } else if appState.hasPersistentDeviceToken {
                    Text(appState.t("compat.persistentDevice"))
                        .font(.system(size: 11.5))
                        .foregroundStyle(palette.muted)
                }
            }
            if !appState.isDemoMode && appState.compatibilityStatus != .compatible {
                CompatibilityStatusBanner(status: appState.compatibilityStatus)
                    .padding(.top, 6)
            }
        }
        .frame(maxWidth: .infinity, minHeight: 52, alignment: .leading)
        .padding(.vertical, 6)
    }
}

// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct SettingsView: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme

    @State private var showSignOutAlert = false
    @State private var showRevokeAllAlert = false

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
                                .font(TonaFont.callout(weight: .medium))
                                .foregroundStyle(palette.accent)
                            Spacer()
                            Image(systemName: "chevron.right")
                                .font(TonaFont.caption(weight: .semibold))
                                .foregroundStyle(palette.faint)
                        }
                        .frame(minHeight: 52)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    Divider().overlay(palette.lineSubtle)

                    syncSection(palette: palette)

                    sectionTitle(appState.t("settings.security"), palette: palette)

                    biometricLockRow(palette: palette)
                    Divider().overlay(palette.lineSubtle)

                    Button {
                        showSignOutAlert = true
                    } label: {
                        HStack {
                            Text(appState.t("settings.signOut"))
                                .font(TonaFont.callout(weight: .medium))
                                .foregroundStyle(palette.danger)
                            Spacer()
                        }
                        .frame(minHeight: 52)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("settings.signOutButton")
                    Divider().overlay(palette.lineSubtle)

                    if !appState.isDemoMode {
                        Button {
                            showRevokeAllAlert = true
                        } label: {
                            HStack {
                                Text(appState.t("settings.revokeAll"))
                                    .font(TonaFont.callout(weight: .medium))
                                    .foregroundStyle(palette.danger)
                                Spacer()
                                if appState.isRevokingAll {
                                    ProgressView()
                                        .scaleEffect(0.85)
                                }
                            }
                            .frame(minHeight: 52)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .disabled(appState.isRevokingAll)
                        .accessibilityIdentifier("settings.revokeAllButton")
                        if let revokeError = appState.revokeAllError {
                            InlineErrorBanner(
                                message: revokeError,
                                dismissLabel: appState.t("common.dismiss"),
                                accessibilityID: "settings.revokeAllError"
                            ) {
                                appState.auth.revokeAllError = nil
                            }
                            .padding(.bottom, 10)
                        }
                        Divider().overlay(palette.lineSubtle)
                    }

                    sectionTitle(appState.t("settings.preferences"), palette: palette)

                    HStack {
                        Text(appState.t("settings.language"))
                            .font(TonaFont.callout(weight: .medium))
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
                            .font(TonaFont.callout(weight: .medium))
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
                        .frame(width: 244)
                    }
                    .frame(minHeight: 54)
                    Divider().overlay(palette.lineSubtle)

                    if let privacyURL = URL(string: "https://github.com/tobias-nawa/tona/blob/main/PRIVACY.md") {
                        Link(destination: privacyURL) {
                            HStack {
                                Text(appState.t("settings.privacyPolicy"))
                                    .font(TonaFont.callout(weight: .medium))
                                    .foregroundStyle(palette.ink)
                                Spacer()
                                Image(systemName: "arrow.up.right")
                                    .font(TonaFont.caption(weight: .semibold))
                                    .foregroundStyle(palette.faint)
                            }
                            .frame(minHeight: 52)
                            .contentShape(Rectangle())
                        }
                        .accessibilityIdentifier("settings.privacyPolicyLink")
                        Divider().overlay(palette.lineSubtle)
                    }

                    Text(appState.t("settings.footerVersion", args: ["version": appVersionDisplay]))
                        .font(TonaFont.mono(.caption))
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
            .toolbarBackground(palette.sheet, for: .navigationBar)
            .toolbarBackground(.visible, for: .navigationBar)
            .alert(
                appState.t("settings.signOutConfirmTitle"),
                isPresented: $showSignOutAlert
            ) {
                Button(appState.t("common.cancel"), role: .cancel) {}
                Button(appState.t("settings.signOutConfirmAction"), role: .destructive) {
                    Task { await appState.signOut(revokeAll: false) }
                }
            } message: {
                Text(signOutConfirmationMessage)
            }
            .alert(
                appState.t("settings.revokeAllConfirmTitle"),
                isPresented: $showRevokeAllAlert
            ) {
                Button(appState.t("common.cancel"), role: .cancel) {}
                Button(appState.t("settings.revokeAllConfirmAction"), role: .destructive) {
                    Task { await appState.signOut(revokeAll: true) }
                }
            } message: {
                Text(revokeAllConfirmationMessage)
            }
        }
    }

    private var signOutConfirmationMessage: String {
        let pending = appState.syncSnapshot.pendingCount
        if pending == 1 { return appState.t("settings.signOutConfirmPendingOne") }
        if pending > 1 { return appState.tf("settings.signOutConfirmPendingMany", count: pending) }
        return appState.t("settings.signOutConfirmMessage")
    }

    private var revokeAllConfirmationMessage: String {
        let pending = appState.syncSnapshot.pendingCount
        if pending == 1 { return appState.t("settings.revokeAllConfirmPendingOne") }
        if pending > 1 { return appState.tf("settings.revokeAllConfirmPendingMany", count: pending) }
        return appState.t("settings.revokeAllConfirmMessage")
    }

    private func syncSection(palette: TonaPalette) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            sectionTitle(appState.t("sync.sectionTitle"), palette: palette)

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(appState.t("sync.offlineMode"))
                        .font(TonaFont.callout(weight: .medium))
                        .foregroundStyle(palette.ink)
                    Text(appState.t("sync.offlineModeHint"))
                        .font(TonaFont.caption())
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
                        .font(TonaFont.subheadline(weight: .medium))
                        .foregroundStyle(palette.ink)
                        .accessibilityIdentifier("settings.syncStatusLabel")
                    Text(lastSyncSummary)
                        .font(TonaFont.mono(.caption))
                        .foregroundStyle(palette.muted)
                }
                Spacer()
                Button(appState.t("sync.syncNow")) {
                    Task { await appState.syncNow() }
                }
                .font(TonaFont.subheadline(weight: .semibold))
                .foregroundStyle(appState.isHostReachable ? palette.accent : palette.faint)
                .buttonStyle(.plain)
                .disabled(!appState.isHostReachable || appState.syncSnapshot.syncState == .syncing)
                .accessibilityIdentifier("settings.syncNowButton")
            }
            .frame(minHeight: 54)
            Divider().overlay(palette.lineSubtle)
            RejectedNoteDraftsView()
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

    private func biometricLockRow(palette: TonaPalette) -> some View {
        let canAuth = appState.lockManager.canAuthenticate()
        let lockLabel = biometricSettingLabel
        return HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text(lockLabel)
                    .font(TonaFont.callout(weight: .medium))
                    .foregroundStyle(canAuth ? palette.ink : palette.muted)
                if !canAuth {
                    Text(appState.t("settings.biometricsUnavailable"))
                        .font(TonaFont.caption())
                        .foregroundStyle(palette.muted)
                }
            }
            Spacer()
            Toggle(
                lockLabel,
                isOn: Binding(
                    get: { canAuth && appState.requireBiometrics },
                    set: { next in
                        if next && !appState.lockManager.canAuthenticate() {
                            appState.requireBiometrics = false
                            appState.showToast(appState.t("settings.biometricsUnavailable"))
                        } else {
                            appState.requireBiometrics = next
                        }
                    }
                )
            )
            .labelsHidden()
            .tint(palette.accent)
            .disabled(!canAuth)
            .accessibilityIdentifier("settings.faceIdToggle")
        }
        .frame(minHeight: 52)
    }

    private var biometricSettingLabel: String {
        switch appState.lockManager.biometryDisplayType() {
        case .faceID: return appState.t("settings.faceId")
        case .touchID: return appState.t("settings.touchId")
        case .passcode: return appState.t("settings.passcodeLock")
        }
    }

    private var appVersionDisplay: String {
        let short = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String
        let version = (short?.isEmpty == false) ? short! : "1.0.0"
        if let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String,
           !build.isEmpty {
            return "\(version) (\(build))"
        }
        return version
    }

    private func sectionTitle(_ title: String, palette: TonaPalette) -> some View {
        Text(title)
            .font(TonaFont.caption(weight: .semibold))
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
                .font(TonaFont.callout(weight: .medium))
                .foregroundStyle(palette.ink)
            Text(ep.transport == .demo ? appState.t(statusKey) : "\(ep.hostDisplay) \u{00B7} \(appState.t(statusKey))")
                .font(TonaFont.mono(.caption))
                .foregroundStyle(palette.muted)
            if !appState.isDemoMode {
                if let info = appState.serverDevicesInfo, info.apiVersion > 0 {
                    let apiLabel = appState.tf("compat.hostApiVersion", count: info.apiVersion)
                    let suffix = appState.hasPersistentDeviceToken
                        ? " \u{00B7} \(appState.t("compat.persistentDevice"))"
                        : ""
                    Text("\(apiLabel)\(suffix)")
                        .font(TonaFont.caption2())
                        .foregroundStyle(palette.muted)
                } else if appState.hasPersistentDeviceToken {
                    Text(appState.t("compat.persistentDevice"))
                        .font(TonaFont.caption2())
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

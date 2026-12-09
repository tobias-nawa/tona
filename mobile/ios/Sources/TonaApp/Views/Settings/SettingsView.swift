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

                    sectionTitle(appState.t("settings.security"), palette: palette)

                    HStack {
                        Text(appState.t("settings.faceId"))
                            .font(.system(size: 14.5, weight: .medium))
                            .foregroundStyle(palette.ink)
                        Spacer()
                        Toggle("", isOn: $appState.requireBiometrics)
                            .labelsHidden()
                            .tint(palette.accent)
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
                            selection: $appState.appearance
                        ) { mode in
                            switch mode {
                            case .system: return appState.t("settings.system")
                            case .light: return appState.t("settings.light")
                            case .dark: return appState.t("settings.dark")
                            }
                        }
                        .frame(width: 210)
                    }
                    .frame(minHeight: 54)
                    Divider().overlay(palette.lineSubtle)

                    Text("tona mobile \u{00B7} v0.9.0 \u{00B7} SwiftUI")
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
        return VStack(alignment: .leading, spacing: 2) {
            Text(ep.name)
                .font(.system(size: 14.5, weight: .medium))
                .foregroundStyle(palette.ink)
            Text("\(ep.hostDisplay) \u{00B7} \(appState.t(statusKey))")
                .font(.system(size: 12, design: .monospaced))
                .foregroundStyle(palette.muted)
        }
        .frame(maxWidth: .infinity, minHeight: 52, alignment: .leading)
    }
}

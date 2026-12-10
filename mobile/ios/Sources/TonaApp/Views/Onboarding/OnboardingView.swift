// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct OnboardingView: View {
    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme

    @State private var showQRScanner = false
    @State private var showManualEntry = false
    @State private var manualURL = ""

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        ScrollView {
            VStack(spacing: 0) {
                heroSection(palette: palette)
                languagePicker
                scanQRButton
                BonjourDiscoverySection(
                    bonjour: appState.bonjour,
                    palette: palette,
                    onSelectServer: { server in
                        manualURL = server.baseURL.absoluteString
                        showManualEntry = true
                    }
                )

                if showManualEntry {
                    manualURLCard(palette: palette)
                }

                if let error = appState.pairingError {
                    errorNotice(message: error, palette: palette)
                }

                footerLinks(palette: palette)
            }
            .padding(.horizontal, 24)
            .padding(.vertical, 28)
            .frame(maxWidth: 480)
            .frame(maxWidth: .infinity)
        }
        .background(palette.sheet.ignoresSafeArea())
        .onAppear { appState.bonjour.start() }
        .onDisappear { appState.bonjour.stop() }
        .fullScreenCover(isPresented: $showQRScanner) {
            QRScannerView(
                hint: appState.t("qr.hint"),
                cancelLabel: appState.t("common.cancel"),
                deniedMessage: appState.t("qr.permissionDenied"),
                openSettingsLabel: appState.t("qr.openSettings"),
                onScanned: { code in
                    showQRScanner = false
                    Task { await appState.pair(rawURL: code) }
                },
                onCancel: { showQRScanner = false }
            )
        }
    }

    private func heroSection(palette: TonaPalette) -> some View {
        VStack(spacing: 12) {
            TonaAppIconTile(size: 56)
            Text(appState.t("onboarding.welcome"))
                .font(.system(size: 22, weight: .semibold))
                .foregroundStyle(palette.ink)
            Text(appState.t("onboarding.subtitle"))
                .font(.system(size: 13.5))
                .foregroundStyle(palette.muted)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 280)
        }
        .padding(.bottom, 20)
    }

    private var languagePicker: some View {
        TonaSegmentedControl(
            items: AppLanguage.allCases,
            selection: $appState.language,
            idPrefix: "onboarding.language",
            label: \.displayName
        )
        .frame(maxWidth: 220)
        .padding(.bottom, 20)
    }

    private var scanQRButton: some View {
        Button {
            showQRScanner = true
        } label: {
            HStack(spacing: 8) {
                Image(systemName: "qrcode.viewfinder")
                Text(appState.t("onboarding.scanQR"))
            }
            .frame(maxWidth: .infinity)
        }
        .buttonStyle(TonaPrimaryButtonStyle())
        .disabled(appState.isPairing)
        .accessibilityIdentifier("onboarding.scanQRButton")
    }

    private func manualURLCard(palette: TonaPalette) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                TextField(appState.t("onboarding.urlPlaceholder"), text: $manualURL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                    .font(.system(size: 14, design: .monospaced))
                    .foregroundStyle(palette.ink)
                    .padding(.horizontal, 12)
                    .frame(height: 44)
                    .background(palette.sheet)
                    .overlay(
                        RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                            .stroke(palette.lineStrong, lineWidth: 1)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))

                Button(appState.t("onboarding.connect")) {
                    Task { await appState.pair(rawURL: manualURL) }
                }
                .buttonStyle(TonaPrimaryButtonStyle())
                .disabled(appState.isPairing)
            }
        }
        .padding(12)
        .background(palette.subpane)
        .overlay(
            RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous)
                .stroke(palette.line, lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
        .padding(.top, 12)
    }

    private func errorNotice(message: String, palette: TonaPalette) -> some View {
        HStack(spacing: 8) {
            Rectangle().fill(palette.danger).frame(width: 3)
            Text(message)
                .font(.system(size: 12.5))
                .foregroundStyle(palette.inkBody)
            Spacer()
        }
        .padding(.vertical, 8)
        .padding(.trailing, 10)
        .background(palette.surface)
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
        .padding(.top, 12)
    }

    private func footerLinks(palette: TonaPalette) -> some View {
        VStack(spacing: 6) {
            Button(appState.t("onboarding.enterManual")) {
                withAnimation(.easeInOut(duration: 0.14)) {
                    showManualEntry.toggle()
                }
            }
            .font(.system(size: 13.5, weight: .medium))
            .foregroundStyle(palette.accent)
            .frame(minHeight: 38)
            .accessibilityIdentifier("onboarding.manualButton")

            Button(appState.t("onboarding.tryDemo")) {
                Task { await appState.enterOfflineDemo() }
            }
            .font(.system(size: 13.5, weight: .medium))
            .foregroundStyle(palette.muted)
            .frame(minHeight: 38)
            .accessibilityIdentifier("onboarding.tryDemoButton")

            if let repoURL = URL(string: "https://github.com/tobias-nawa/tona/blob/main/docs/desktop-server.md") {
                Link(destination: repoURL) {
                    HStack(spacing: 4) {
                        Text(appState.t("onboarding.getServer"))
                        Image(systemName: "arrow.up.right")
                            .font(.system(size: 10.5, weight: .semibold))
                    }
                    .font(.system(size: 12.5))
                    .foregroundStyle(palette.muted)
                    .frame(minHeight: 34)
                }
                .padding(.top, 6)
                .accessibilityIdentifier("onboarding.getServerLink")
            }
        }
        .padding(.top, 24)
    }
}

private struct BonjourDiscoverySection: View {
    @EnvironmentObject private var appState: AppState
    @ObservedObject var bonjour: BonjourBrowser
    let palette: TonaPalette
    let onSelectServer: (ServerEndpoint) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(appState.t("onboarding.discovered"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(palette.muted)
                Spacer()
                if !bonjour.isSearching {
                    Button(appState.t("onboarding.rescan")) {
                        bonjour.start()
                    }
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(palette.accent)
                    .buttonStyle(.plain)
                }
            }
            .padding(.top, 24)

            Divider().overlay(palette.lineSubtle)

            if bonjour.discoveredServers.isEmpty {
                HStack(spacing: 10) {
                    if bonjour.isSearching {
                        ProgressView().scaleEffect(0.8)
                        Text(appState.t("onboarding.scanning"))
                            .font(.system(size: 13))
                            .foregroundStyle(palette.muted)
                    } else {
                        Image(systemName: "wifi")
                            .font(.system(size: 13))
                            .foregroundStyle(palette.muted)
                        Text(appState.t("onboarding.noServers"))
                            .font(.system(size: 13))
                            .foregroundStyle(palette.muted)
                    }
                }
                .padding(.vertical, 14)
            } else {
                ForEach(bonjour.discoveredServers) { server in
                    serverRow(server)
                    Divider().overlay(palette.lineSubtle)
                }
            }
        }
    }

    private func serverRow(_ server: ServerEndpoint) -> some View {
        Button {
            onSelectServer(server)
        } label: {
            HStack(spacing: 12) {
                Image(systemName: server.transport == .https ? "server.rack" : "desktopcomputer")
                    .font(.system(size: 16))
                    .foregroundStyle(palette.inkSoft)
                    .frame(width: 36, height: 36)
                    .background(palette.surface)
                    .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                VStack(alignment: .leading, spacing: 2) {
                    Text(server.name)
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(palette.ink)
                    Text("\(server.hostDisplay) \u{00B7} \(server.transport.rawValue)")
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(palette.muted)
                }
                Spacer()
                Image(systemName: "chevron.right")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(palette.faint)
            }
            .frame(minHeight: 56)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct VoiceDictationSheet: View {
    public let onTranscribed: (String) -> Void

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var chatVM: ChatViewModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme
    @Environment(\.scenePhase) private var scenePhase

    @StateObject private var recorder = AudioRecorderService()
    @State private var isTranscribing = false
    @State private var capturedWAVData: Data?
    @State private var errorMessage: String?
    @State private var transcribeTask: Task<Void, Never>?
    @State private var isDismissed = false

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        let hasCapturedAudio = capturedWAVData != nil
        VStack(spacing: 16) {
            HStack {
                Text(isTranscribing ? appState.t("voice.transcribing") : appState.t("voice.listening"))
                    .font(TonaFont.headline())
                    .foregroundStyle(palette.ink)
                Spacer()
                Text(formattedTime(recorder.elapsedSeconds))
                    .font(TonaFont.mono(.callout, weight: .semibold))
                    .foregroundStyle(palette.accent)
            }

            waveformView(palette: palette)

            HStack(spacing: 6) {
                Image(systemName: "checkmark.circle")
                    .font(TonaFont.caption())
                Text(appState.t("voice.caption"))
                    .font(TonaFont.caption())
            }
            .foregroundStyle(palette.muted)

            if let error = activeErrorMessage {
                Text(error)
                    .font(TonaFont.footnote())
                    .foregroundStyle(palette.danger)
                    .multilineTextAlignment(.center)
            }

            HStack(spacing: 10) {
                Button(appState.t("common.cancel")) {
                    cancelAndCleanup()
                    dismiss()
                }
                .buttonStyle(TonaSecondaryButtonStyle())
                .frame(maxWidth: .infinity)

                if hasCapturedAudio {
                    Button(appState.t("sync.retry")) {
                        retryTranscription()
                    }
                    .buttonStyle(TonaPrimaryButtonStyle())
                    .frame(maxWidth: .infinity)
                    .disabled(isTranscribing)
                } else {
                    Button(appState.t("common.send")) {
                        finishAndTranscribe()
                    }
                    .buttonStyle(TonaPrimaryButtonStyle())
                    .frame(maxWidth: .infinity)
                    .disabled(!recorder.isRecording || isTranscribing)
                }
            }
        }
        .padding(20)
        .background(palette.sheet.ignoresSafeArea())
        .task {
            guard !isDismissed else { return }
            _ = await recorder.startRecording()
            if Task.isCancelled || isDismissed {
                recorder.cancel()
            }
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .background {
                recorder.cancel()
            }
        }
        .onChange(of: appState.showOnboarding) { _, onboarding in
            if onboarding {
                cancelAndCleanup()
                dismiss()
            }
        }
        .onDisappear {
            cancelAndCleanup()
        }
    }

    private func waveformView(palette: TonaPalette) -> some View {
        let weights: [Double] = [
            0.35, 0.55, 0.42, 0.72, 0.48, 0.85, 0.62, 0.44, 0.78,
            0.54, 0.92, 0.68, 0.46, 0.82, 0.64, 0.88, 0.58, 0.40,
            0.74, 0.52, 0.66, 0.44, 0.60, 0.38,
        ]
        return HStack(alignment: .center, spacing: 4) {
            ForEach(Array(weights.enumerated()), id: \.offset) { _, base in
                let scale = max(0.25, min(1.0, base * (0.45 + recorder.normalizedLevel * 0.75)))
                RoundedRectangle(cornerRadius: 2, style: .continuous)
                    .fill(palette.accent)
                    .frame(width: 4, height: CGFloat(scale) * 48)
                    .animation(.easeInOut(duration: 0.16), value: recorder.normalizedLevel)
            }
        }
        .frame(maxWidth: .infinity)
        .frame(height: 76)
        .background(palette.subpane)
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
    }

    private var activeErrorMessage: String? {
        if let errorMessage {
            return errorMessage
        }
        if recorder.permissionDenied {
            return appState.t("voice.micPermissionDenied")
        }
        return recorder.errorMessage
    }

    private func cancelAndCleanup() {
        isDismissed = true
        transcribeTask?.cancel()
        transcribeTask = nil
        capturedWAVData = nil
        recorder.cancel()
    }

    private func finishAndTranscribe() {
        guard !isDismissed else { return }
        isTranscribing = true
        errorMessage = nil
        transcribeTask?.cancel()
        transcribeTask = Task {
            defer {
                if !Task.isCancelled, !isDismissed {
                    transcribeTask = nil
                }
            }
            let wavData = await recorder.stopAndReadWAV()
            guard !Task.isCancelled, !isDismissed else { return }
            guard let wavData, !wavData.isEmpty else {
                errorMessage = appState.t("voice.recordingFailed")
                isTranscribing = false
                return
            }
            capturedWAVData = wavData
            await transcribe(wavData)
        }
    }

    private func retryTranscription() {
        guard !isDismissed else { return }
        guard let wavData = capturedWAVData, !wavData.isEmpty else {
            errorMessage = appState.t("voice.recordingFailed")
            return
        }
        isTranscribing = true
        errorMessage = nil
        transcribeTask?.cancel()
        transcribeTask = Task {
            defer {
                if !Task.isCancelled, !isDismissed {
                    transcribeTask = nil
                }
            }
            await transcribe(wavData)
        }
    }

    private func transcribe(_ wavData: Data) async {
        do {
            let text = try await chatVM.transcribeWAV(wavData, language: appState.language)
            guard !Task.isCancelled, !isDismissed else { return }
            capturedWAVData = nil
            isTranscribing = false
            onTranscribed(text)
            dismiss()
        } catch {
            guard !Task.isCancelled, !isDismissed else { return }
            errorMessage = error.localizedDescription
            isTranscribing = false
        }
    }

    private func formattedTime(_ seconds: Int) -> String {
        String(format: "%02d:%02d", seconds / 60, seconds % 60)
    }
}

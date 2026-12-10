// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import AVFoundation
import Foundation
import TonaCore

private struct UncheckedRecorderBox: @unchecked Sendable {
    let recorder: AVAudioRecorder
}

private enum AudioRecorderStartError: Error {
    case failedToStart
}

@MainActor
public final class AudioRecorderService: NSObject, ObservableObject {
    @Published public private(set) var isRecording: Bool = false
    @Published public private(set) var elapsedSeconds: Int = 0
    @Published public private(set) var normalizedLevel: Double = 0.2
    @Published public private(set) var permissionDenied: Bool = false
    @Published public private(set) var errorMessage: String?

    private var sessionGate = RecordingSessionGate()
    private var recorder: AVAudioRecorder?
    private var recordingURL: URL?
    private var timer: Timer?
    private var meterTicks: Int = 0

    public func startRecording() async -> Bool {
        let generation = sessionGate.beginSession()
        permissionDenied = false
        errorMessage = nil
        let granted = await requestPermission()
        guard sessionGate.isCurrent(generation) else {
            return false
        }
        guard granted else {
            permissionDenied = true
            return false
        }
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("tona-dictation-\(UUID().uuidString).wav")
        do {
            let startedBox = try await Task.detached(priority: .userInitiated) {
                let audioSession = AVAudioSession.sharedInstance()
                try audioSession.setCategory(.playAndRecord, mode: .spokenAudio, options: [.defaultToSpeaker])
                try audioSession.setActive(true)

                let settings: [String: Any] = [
                    AVFormatIDKey: Int(kAudioFormatLinearPCM),
                    AVSampleRateKey: 16_000.0,
                    AVNumberOfChannelsKey: 1,
                    AVLinearPCMBitDepthKey: 16,
                    AVLinearPCMIsFloatKey: false,
                    AVLinearPCMIsBigEndianKey: false,
                ]
                let newRecorder = try AVAudioRecorder(url: tempURL, settings: settings)
                newRecorder.isMeteringEnabled = true
                guard newRecorder.record() else {
                    try? audioSession.setActive(false, options: .notifyOthersOnDeactivation)
                    throw AudioRecorderStartError.failedToStart
                }
                return UncheckedRecorderBox(recorder: newRecorder)
            }.value

            guard sessionGate.isCurrent(generation) else {
                cleanupRecorderOffMainActor(startedBox, url: tempURL)
                return false
            }

            recorder = startedBox.recorder
            recordingURL = tempURL
            elapsedSeconds = 0
            isRecording = true
            errorMessage = nil
            startMeterTimer()
            return true
        } catch {
            cleanupRecorderOffMainActor(nil, url: tempURL)
            if sessionGate.isCurrent(generation), !(error is AudioRecorderStartError) {
                errorMessage = error.localizedDescription
            }
            return false
        }
    }

    public func stopAndReadWAV() async -> Data? {
        _ = sessionGate.invalidate()
        timer?.invalidate()
        timer = nil
        let activeBox = recorder.map(UncheckedRecorderBox.init)
        recorder = nil
        isRecording = false
        let url = recordingURL
        recordingURL = nil

        return await Task.detached(priority: .userInitiated) {
            activeBox?.recorder.stop()
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            guard let url else { return nil }
            defer { try? FileManager.default.removeItem(at: url) }
            return try? Data(contentsOf: url)
        }.value
    }

    /// Stops recording and deletes the temp WAV file off `@MainActor` without reading it into RAM.
    public func cancel() {
        _ = sessionGate.invalidate()
        timer?.invalidate()
        timer = nil
        let activeBox = recorder.map(UncheckedRecorderBox.init)
        recorder = nil
        isRecording = false
        let url = recordingURL
        recordingURL = nil
        cleanupRecorderOffMainActor(activeBox, url: url)
    }

    private func cleanupRecorderOffMainActor(_ box: UncheckedRecorderBox?, url: URL?) {
        Task.detached(priority: .utility) {
            box?.recorder.stop()
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            if let url {
                try? FileManager.default.removeItem(at: url)
            }
        }
    }

    private func startMeterTimer() {
        timer?.invalidate()
        meterTicks = 0
        timer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let recorder = self.recorder, self.isRecording else { return }
                recorder.updateMeters()
                let power = recorder.averagePower(forChannel: 0)
                let clamped = max(-50.0, min(0.0, Double(power)))
                self.normalizedLevel = (clamped + 50.0) / 50.0
                self.meterTicks += 1
                if self.meterTicks % 5 == 0 {
                    self.elapsedSeconds += 1
                }
            }
        }
    }

    private func requestPermission() async -> Bool {
        await withCheckedContinuation { continuation in
            AVAudioApplication.requestRecordPermission { granted in
                continuation.resume(returning: granted)
            }
        }
    }
}

// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import AVFoundation
import Foundation

@MainActor
public final class AudioRecorderService: NSObject, ObservableObject {
    @Published public private(set) var isRecording: Bool = false
    @Published public private(set) var elapsedSeconds: Int = 0
    @Published public private(set) var normalizedLevel: Double = 0.2
    @Published public private(set) var errorMessage: String?

    private var recorder: AVAudioRecorder?
    private var recordingURL: URL?
    private var timer: Timer?
    private var meterTicks: Int = 0

    public func startRecording() async -> Bool {
        let granted = await requestPermission()
        guard granted else {
            errorMessage = "Microphone permission is required for voice dictation."
            return false
        }
        do {
            let audioSession = AVAudioSession.sharedInstance()
            try audioSession.setCategory(.playAndRecord, mode: .spokenAudio, options: [.defaultToSpeaker])
            try audioSession.setActive(true)

            let tempURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("tona-dictation-\(UUID().uuidString).wav")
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
            newRecorder.record()

            recorder = newRecorder
            recordingURL = tempURL
            elapsedSeconds = 0
            isRecording = true
            errorMessage = nil
            startMeterTimer()
            return true
        } catch {
            errorMessage = error.localizedDescription
            return false
        }
    }

    public func stopAndReadWAV() -> Data? {
        timer?.invalidate()
        timer = nil
        recorder?.stop()
        recorder = nil
        isRecording = false

        guard let url = recordingURL else { return nil }
        recordingURL = nil
        defer { try? FileManager.default.removeItem(at: url) }
        return try? Data(contentsOf: url)
    }

    public func cancel() {
        _ = stopAndReadWAV()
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

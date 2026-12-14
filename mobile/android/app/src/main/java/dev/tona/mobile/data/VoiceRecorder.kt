// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.data

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.min
import kotlin.math.sqrt

open class VoiceRecorder(
    private val maxPcmBytes: Int = MAX_PCM_BYTES,
) {
    private val lifecycleLock = Any()
    private val generation = AtomicLong(0L)
    private val disposed = AtomicBoolean(false)
    private var audioRecord: AudioRecord? = null
    private var captureThread: Thread? = null
    private var activeStopFlag: AtomicBoolean? = null
    private val pcmStream = ByteArrayOutputStream()

    fun currentGeneration(): Long = generation.get()

    fun isDisposed(): Boolean = disposed.get()

    fun invalidatePendingStart() {
        generation.incrementAndGet()
    }

    fun markDisposed() {
        disposed.set(true)
        generation.incrementAndGet()
    }

    internal fun startIfGeneration(
        expectedGeneration: Long,
        onAmplitude: (Float) -> Unit,
        onError: (Int) -> Unit = {},
        onMaxDurationReached: () -> Unit = {},
    ): Boolean = synchronized(lifecycleLock) {
        if (disposed.get() || generation.get() != expectedGeneration) return false
        start(onAmplitude, onError, onMaxDurationReached)
    }

    @SuppressLint("MissingPermission")
    open fun start(
        onAmplitude: (Float) -> Unit,
        onError: (Int) -> Unit = {},
        onMaxDurationReached: () -> Unit = {},
    ): Boolean = synchronized(lifecycleLock) {
        if (disposed.get()) return false
        val startGen = generation.get()
        if (activeStopFlag?.get() == false) return true
        if (audioRecord != null) {
            stopCaptureLocked(joinTimeoutMs = 300L)
        }
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (minBuf <= 0 || disposed.get() || generation.get() != startGen) return false
        val record = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2,
        )
        if (record.state != AudioRecord.STATE_INITIALIZED || disposed.get() || generation.get() != startGen) {
            record.release()
            return false
        }
        synchronized(pcmStream) { pcmStream.reset() }
        val stopFlag = AtomicBoolean(false)
        audioRecord = record
        activeStopFlag = stopFlag
        record.startRecording()
        val sampleBufSize = (minBuf / 2).coerceAtLeast(256)
        captureThread = Thread({
            runCaptureLoop(
                sampleBufSize = sampleBufSize,
                readSamples = { buf, off, len -> record.read(buf, off, len) },
                onAmplitude = onAmplitude,
                onError = onError,
                onMaxDurationReached = onMaxDurationReached,
                stopFlag = stopFlag,
            )
        }, "tona-voice-capture").apply { start() }
        true
    }

    internal fun runCaptureLoop(
        sampleBufSize: Int,
        readSamples: (ShortArray, Int, Int) -> Int,
        onAmplitude: (Float) -> Unit,
        onError: (Int) -> Unit = {},
        onMaxDurationReached: () -> Unit = {},
        stopFlag: AtomicBoolean = AtomicBoolean(false),
    ) {
        val buf = ShortArray(sampleBufSize.coerceAtLeast(1))
        val byteBuf = ByteArray(buf.size * 2)
        var totalBytes = 0
        while (!stopFlag.get() && !Thread.currentThread().isInterrupted) {
            val read = readSamples(buf, 0, buf.size)
            if (stopFlag.get()) return
            if (read < 0) {
                stopFlag.set(true)
                onError(read)
                return
            }
            if (read == 0) {
                try {
                    Thread.sleep(10L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return
                }
                continue
            }
            var sumSq = 0.0
            for (i in 0 until read) {
                val s = buf[i].toInt()
                sumSq += s * s
                byteBuf[i * 2] = (s and 0xFF).toByte()
                byteBuf[i * 2 + 1] = ((s ushr 8) and 0xFF).toByte()
            }
            val remaining = (maxPcmBytes - totalBytes).coerceAtLeast(0)
            val bytesToWrite = min(read * 2, remaining)
            if (bytesToWrite > 0) {
                synchronized(pcmStream) {
                    pcmStream.write(byteBuf, 0, bytesToWrite)
                }
                totalBytes += bytesToWrite
            }
            val rms = sqrt(sumSq / read) / 32768.0
            onAmplitude(min(1f, (rms * 4.0).toFloat()))
            if (totalBytes >= maxPcmBytes) {
                stopFlag.set(true)
                onMaxDurationReached()
                return
            }
        }
    }

    open fun stopAndBuildWav(): ByteArray = synchronized(lifecycleLock) {
        stopCaptureLocked(joinTimeoutMs = 500L)
        val pcm = synchronized(pcmStream) {
            val bytes = pcmStream.toByteArray()
            pcmStream.reset()
            bytes
        }
        encodeWav(pcm)
    }

    open fun cancel() = synchronized(lifecycleLock) {
        generation.incrementAndGet()
        stopCaptureLocked(joinTimeoutMs = 300L)
        synchronized(pcmStream) { pcmStream.reset() }
    }

    open fun close() {
        markDisposed()
        cancel()
    }

    internal fun attachTestSession(stopFlag: AtomicBoolean, thread: Thread) = synchronized(lifecycleLock) {
        activeStopFlag = stopFlag
        captureThread = thread
    }

    private fun stopCaptureLocked(joinTimeoutMs: Long) {
        activeStopFlag?.set(true)
        activeStopFlag = null
        val record = audioRecord
        audioRecord = null
        val thread = captureThread
        captureThread = null
        runCatching { record?.stop() }
        thread?.interrupt()
        runCatching { thread?.join(joinTimeoutMs) }
        runCatching { record?.release() }
    }

    companion object {
        const val SAMPLE_RATE = 16_000
        private const val CHANNELS = 1
        private const val BITS_PER_SAMPLE = 16
        private const val MAX_DURATION_SECONDS = 10 * 60
        const val MAX_PCM_BYTES = SAMPLE_RATE * CHANNELS * (BITS_PER_SAMPLE / 8) * MAX_DURATION_SECONDS

        fun encodeWav(pcmData: ByteArray): ByteArray {
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            val byteRate = SAMPLE_RATE * CHANNELS * (BITS_PER_SAMPLE / 8)
            val blockAlign = (CHANNELS * (BITS_PER_SAMPLE / 8)).toShort()
            header.put("RIFF".toByteArray(Charsets.US_ASCII))
            header.putInt(36 + pcmData.size)
            header.put("WAVE".toByteArray(Charsets.US_ASCII))
            header.put("fmt ".toByteArray(Charsets.US_ASCII))
            header.putInt(16)
            header.putShort(1)
            header.putShort(CHANNELS.toShort())
            header.putInt(SAMPLE_RATE)
            header.putInt(byteRate)
            header.putShort(blockAlign)
            header.putShort(BITS_PER_SAMPLE.toShort())
            header.put("data".toByteArray(Charsets.US_ASCII))
            header.putInt(pcmData.size)
            return header.array() + pcmData
        }
    }
}

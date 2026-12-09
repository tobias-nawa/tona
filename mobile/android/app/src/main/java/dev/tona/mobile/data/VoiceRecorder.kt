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
import kotlin.math.min
import kotlin.math.sqrt

class VoiceRecorder {
    private var audioRecord: AudioRecord? = null
    private var captureThread: Thread? = null
    private val pcmStream = ByteArrayOutputStream()

    @Volatile
    private var recording = false

    @SuppressLint("MissingPermission")
    fun start(onAmplitude: (Float) -> Unit): Boolean {
        if (recording) return true
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (minBuf <= 0) return false
        val record = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2,
        )
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            return false
        }
        pcmStream.reset()
        audioRecord = record
        recording = true
        record.startRecording()
        captureThread = Thread {
            val buf = ShortArray(minBuf / 2)
            val byteBuf = ByteArray(buf.size * 2)
            while (recording) {
                val read = record.read(buf, 0, buf.size)
                if (read > 0) {
                    var sumSq = 0.0
                    for (i in 0 until read) {
                        val s = buf[i].toInt()
                        sumSq += s * s
                        byteBuf[i * 2] = (s and 0xFF).toByte()
                        byteBuf[i * 2 + 1] = ((s ushr 8) and 0xFF).toByte()
                    }
                    synchronized(pcmStream) {
                        pcmStream.write(byteBuf, 0, read * 2)
                    }
                    val rms = sqrt(sumSq / read) / 32768.0
                    onAmplitude(min(1f, (rms * 4.0).toFloat()))
                }
            }
        }.apply { start() }
        return true
    }

    fun stopAndBuildWav(): ByteArray {
        recording = false
        runCatching { audioRecord?.stop() }
        runCatching { captureThread?.join(500) }
        runCatching { audioRecord?.release() }
        audioRecord = null
        captureThread = null
        val pcm = synchronized(pcmStream) { pcmStream.toByteArray() }
        return encodeWav(pcm)
    }

    fun cancel() {
        recording = false
        runCatching { audioRecord?.stop() }
        runCatching { captureThread?.join(300) }
        runCatching { audioRecord?.release() }
        audioRecord = null
        captureThread = null
        synchronized(pcmStream) { pcmStream.reset() }
    }

    companion object {
        const val SAMPLE_RATE = 16_000
        private const val CHANNELS = 1
        private const val BITS_PER_SAMPLE = 16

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

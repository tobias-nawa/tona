// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import android.content.Context
import kotlinx.serialization.json.Json
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.nio.file.attribute.PosixFilePermission
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/**
 * Atomic persistent local workspace store in app-private internal storage (`filesDir/tona_offline/`).
 *
 * Enforces owner-only (`0700` dir / `0600` file) permissions and atomic unique temp-file + fsync + rename writes.
 */
class OfflineWorkspaceStore(
    private val baseDir: File,
    private val coalesceDelayMs: Long = DEFAULT_COALESCE_DELAY_MS,
    private val extraCleanupDirs: List<File> = emptyList(),
) {
    constructor(context: Context) : this(
        baseDir = File(context.applicationContext.filesDir, STORE_DIR_NAME),
        extraCleanupDirs = listOf(File(context.applicationContext.cacheDir, SHARE_SPOOL_DIR)),
    )

    private val lock = Any()
    private val flushLock = Any()
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
        prettyPrint = false
    }
    private val writeCount = AtomicInteger(0)
    private var pendingSnapshot: WorkspaceSnapshot? = null
    private var pendingFlushTask: ScheduledFuture<*>? = null
    private var flushExecutor: ScheduledExecutorService? = null

    private val snapshotFile: File get() = File(baseDir, SNAPSHOT_FILE)
    private val uploadsDir: File get() = File(baseDir, UPLOADS_DIR)

    internal fun diskWriteCount(): Int = writeCount.get()

    internal fun hasPendingFlush(): Boolean = synchronized(flushLock) {
        pendingSnapshot != null || pendingFlushTask?.let { !it.isCancelled && !it.isDone } == true
    }

    fun load(): WorkspaceSnapshot = synchronized(lock) {
        val pending = synchronized(flushLock) { pendingSnapshot }
        if (pending != null) return pending
        ensureDirectories()
        if (!snapshotFile.isFile) {
            return WorkspaceSnapshot()
        }
        return runCatching {
            val raw = snapshotFile.readText(Charsets.UTF_8)
            json.decodeFromString(WorkspaceSnapshot.serializer(), raw)
        }.getOrElse { WorkspaceSnapshot() }
    }

    fun save(snapshot: WorkspaceSnapshot) {
        synchronized(lock) {
            cancelPendingFlush()
            saveDirect(snapshot)
        }
    }

    fun scheduleSave(snapshot: WorkspaceSnapshot) {
        if (coalesceDelayMs <= 0L) {
            save(snapshot)
            return
        }
        synchronized(flushLock) {
            pendingSnapshot = snapshot
            pendingFlushTask?.cancel(false)
            val exec = flushExecutor ?: Executors.newSingleThreadScheduledExecutor { r ->
                Thread(r, "tona-store-flush").apply { isDaemon = true }
            }.also { flushExecutor = it }
            pendingFlushTask = exec.schedule({ flushPending() }, coalesceDelayMs, TimeUnit.MILLISECONDS)
        }
    }

    fun flushPending() {
        synchronized(lock) {
            val toWrite = synchronized(flushLock) {
                pendingFlushTask?.cancel(false)
                pendingFlushTask = null
                val snap = pendingSnapshot
                pendingSnapshot = null
                snap
            } ?: return
            saveDirect(toWrite)
        }
    }

    private fun cancelPendingFlush() {
        synchronized(flushLock) {
            pendingFlushTask?.cancel(false)
            pendingFlushTask = null
            pendingSnapshot = null
        }
    }

    private fun saveDirect(snapshot: WorkspaceSnapshot) = synchronized(lock) {
        ensureDirectories()
        val encoded = json.encodeToString(WorkspaceSnapshot.serializer(), snapshot)
        writeAtomically(snapshotFile) { out ->
            out.write(encoded.toByteArray(Charsets.UTF_8))
        }
        writeCount.incrementAndGet()
    }

    fun saveUploadBlob(id: String, bytes: ByteArray): String = synchronized(lock) {
        require(bytes.size.toLong() <= MAX_UPLOAD_BLOB_BYTES) {
            "Upload exceeds maximum offline queue size of 50 MiB."
        }
        val targetInfo = prepareUploadTarget(id)
        writeAtomically(targetInfo.second) { out -> out.write(bytes) }
        targetInfo.first
    }

    fun saveUploadBlobFromFile(id: String, sourceFile: File): String = synchronized(lock) {
        require(sourceFile.isFile) { "Source upload file does not exist." }
        require(sourceFile.length() <= MAX_UPLOAD_BLOB_BYTES) {
            "Upload exceeds maximum offline queue size of 50 MiB."
        }
        val targetInfo = prepareUploadTarget(id)
        writeAtomically(targetInfo.second) { out ->
            val buf = ByteArray(COPY_BUFFER_BYTES)
            var total = 0L
            FileInputStream(sourceFile).use { input ->
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    total += read.toLong()
                    require(total <= MAX_UPLOAD_BLOB_BYTES) {
                        "Upload exceeds maximum offline queue size of 50 MiB."
                    }
                    out.write(buf, 0, read)
                }
            }
        }
        targetInfo.first
    }

    fun resolveUploadFileForRead(relativeFile: String): File? = synchronized(lock) {
        val target = resolveUploadFile(relativeFile) ?: return null
        if (!target.isFile) return null
        target
    }

    fun readUploadBlob(relativeFile: String): ByteArray? = synchronized(lock) {
        val target = resolveUploadFileForRead(relativeFile) ?: return null
        return runCatching { target.readBytes() }.getOrNull()
    }

    fun deleteUploadBlob(relativeFile: String) = synchronized(lock) {
        val target = resolveUploadFile(relativeFile) ?: return
        if (target.isFile) {
            target.delete()
        }
    }

    fun clear() {
        synchronized(lock) {
            cancelPendingFlush()
            if (baseDir.exists()) {
                baseDir.deleteRecursively()
            }
            for (dir in extraCleanupDirs) {
                if (dir.exists()) {
                    dir.deleteRecursively()
                }
            }
            ensureDirectories()
        }
    }

    private fun prepareUploadTarget(id: String): Pair<String, File> {
        val safeId = sanitizeId(id)
        ensureDirectories()
        val relative = "$UPLOADS_DIR/$safeId.bin"
        val target = resolveUploadFile(relative)
            ?: throw IllegalArgumentException("Invalid upload path.")
        return relative to target
    }

    private fun resolveUploadFile(relativeFile: String): File? {
        if (relativeFile.isBlank() || relativeFile.contains("..")) return null
        val canonicalUploads = uploadsDir.canonicalFile
        val candidate = File(baseDir, relativeFile).canonicalFile
        if (!candidate.path.startsWith(canonicalUploads.path + File.separator)) return null
        return candidate
    }

    private fun ensureDirectories() {
        if (!baseDir.exists()) baseDir.mkdirs()
        applyOwnerOnlyPermissions(baseDir, isDirectory = true)
        if (!uploadsDir.exists()) uploadsDir.mkdirs()
        applyOwnerOnlyPermissions(uploadsDir, isDirectory = true)
    }

    private fun writeAtomically(target: File, writer: (OutputStream) -> Unit) {
        val parent = target.parentFile ?: baseDir
        if (!parent.exists()) parent.mkdirs()
        val prefix = if (target.name == SNAPSHOT_FILE) {
            "workspace"
        } else {
            target.nameWithoutExtension.filter { it.isLetterOrDigit() || it == '-' || it == '_' }
                .take(24)
                .padEnd(3, '_')
        }
        val temp = File.createTempFile(prefix, ".tmp", parent)
        var moved = false
        try {
            FileOutputStream(temp).use { fos ->
                writer(fos)
                fos.flush()
                runCatching { fos.fd.sync() }
            }
            applyOwnerOnlyPermissions(temp, isDirectory = false)
            try {
                Files.move(
                    temp.toPath(),
                    target.toPath(),
                    StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE,
                )
            } catch (_: Exception) {
                if (!temp.renameTo(target)) {
                    Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
                }
            }
            moved = true
            applyOwnerOnlyPermissions(target, isDirectory = false)
        } finally {
            if (!moved && temp.exists()) {
                runCatching { temp.delete() }
            }
        }
    }

    private fun applyOwnerOnlyPermissions(file: File, isDirectory: Boolean) {
        file.setReadable(false, false)
        file.setWritable(false, false)
        file.setExecutable(false, false)
        file.setReadable(true, true)
        file.setWritable(true, true)
        if (isDirectory) {
            file.setExecutable(true, true)
        }
        runCatching {
            val perms = if (isDirectory) {
                setOf(
                    PosixFilePermission.OWNER_READ,
                    PosixFilePermission.OWNER_WRITE,
                    PosixFilePermission.OWNER_EXECUTE,
                )
            } else {
                setOf(
                    PosixFilePermission.OWNER_READ,
                    PosixFilePermission.OWNER_WRITE,
                )
            }
            Files.setPosixFilePermissions(file.toPath(), perms)
        }
    }

    private fun sanitizeId(raw: String): String {
        val cleaned = raw.filter { it.isLetterOrDigit() || it == '-' || it == '_' }
        return cleaned.ifBlank { UuidV7.generate() }
    }

    companion object {
        private const val STORE_DIR_NAME = "tona_offline"
        internal const val SHARE_SPOOL_DIR = "share_spool"
        private const val SNAPSHOT_FILE = "workspace.json"
        private const val UPLOADS_DIR = "uploads"
        private const val COPY_BUFFER_BYTES = 16 * 1024
        private const val DEFAULT_COALESCE_DELAY_MS = 250L
        const val MAX_UPLOAD_BLOB_BYTES = 50L * 1024L * 1024L
    }
}

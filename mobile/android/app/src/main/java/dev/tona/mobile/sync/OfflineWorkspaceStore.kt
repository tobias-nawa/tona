// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.sync

import android.content.Context
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.nio.file.attribute.PosixFilePermission

/**
 * Atomic persistent local workspace store in app-private internal storage (`filesDir/tona_offline/`).
 *
 * Enforces owner-only (`0700` dir / `0600` file) permissions and atomic temp-file + fsync + rename writes.
 */
class OfflineWorkspaceStore(private val baseDir: File) {
    constructor(context: Context) : this(File(context.applicationContext.filesDir, STORE_DIR_NAME))

    private val lock = Any()
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
        prettyPrint = false
    }

    private val snapshotFile: File get() = File(baseDir, SNAPSHOT_FILE)
    private val uploadsDir: File get() = File(baseDir, UPLOADS_DIR)

    fun load(): WorkspaceSnapshot = synchronized(lock) {
        ensureDirectories()
        if (!snapshotFile.isFile) {
            return WorkspaceSnapshot()
        }
        return runCatching {
            val raw = snapshotFile.readText(Charsets.UTF_8)
            json.decodeFromString(WorkspaceSnapshot.serializer(), raw)
        }.getOrElse { WorkspaceSnapshot() }
    }

    fun save(snapshot: WorkspaceSnapshot) = synchronized(lock) {
        ensureDirectories()
        val encoded = json.encodeToString(WorkspaceSnapshot.serializer(), snapshot)
        writeAtomically(snapshotFile, encoded.toByteArray(Charsets.UTF_8))
    }

    fun saveUploadBlob(id: String, bytes: ByteArray): String = synchronized(lock) {
        require(bytes.size.toLong() <= MAX_UPLOAD_BLOB_BYTES) {
            "Upload exceeds maximum offline queue size of 50 MiB."
        }
        val safeId = sanitizeId(id)
        ensureDirectories()
        val relative = "$UPLOADS_DIR/$safeId.bin"
        val target = resolveUploadFile(relative)
            ?: throw IllegalArgumentException("Invalid upload path.")
        writeAtomically(target, bytes)
        relative
    }

    fun readUploadBlob(relativeFile: String): ByteArray? = synchronized(lock) {
        val target = resolveUploadFile(relativeFile) ?: return null
        if (!target.isFile) return null
        return runCatching { target.readBytes() }.getOrNull()
    }

    fun deleteUploadBlob(relativeFile: String) = synchronized(lock) {
        val target = resolveUploadFile(relativeFile) ?: return
        if (target.isFile) {
            target.delete()
        }
    }

    fun clear() = synchronized(lock) {
        if (baseDir.exists()) {
            baseDir.deleteRecursively()
        }
        ensureDirectories()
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

    private fun writeAtomically(target: File, data: ByteArray) {
        val parent = target.parentFile ?: baseDir
        if (!parent.exists()) parent.mkdirs()
        val temp = File(parent, "${target.name}.tmp")
        FileOutputStream(temp).use { fos ->
            fos.write(data)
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
        applyOwnerOnlyPermissions(target, isDirectory = false)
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
        private const val SNAPSHOT_FILE = "workspace.json"
        private const val UPLOADS_DIR = "uploads"
        const val MAX_UPLOAD_BLOB_BYTES = 50L * 1024L * 1024L
    }
}

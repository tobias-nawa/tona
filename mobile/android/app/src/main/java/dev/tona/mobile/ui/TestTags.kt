// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package dev.tona.mobile.ui

import dev.tona.mobile.data.AppLanguage
import dev.tona.mobile.data.AppThemeMode
import dev.tona.mobile.data.MainTab
import java.util.Locale

/**
 * Centralized deterministic `Modifier.testTag` identifiers for Compose UI tests.
 */
object TestTags {
    fun navTab(tab: MainTab): String = "nav_tab_${tab.name.lowercase(Locale.ROOT)}"

    const val OFFLINE_BANNER = "offline_sync_banner"
    const val SYNC_NOW_BUTTON = "sync_now_button"
    const val CONFLICT_COPY_BANNER = "conflict_copy_banner"
    const val CONFLICT_DISMISS_BUTTON = "conflict_dismiss_button"
    const val COMPATIBILITY_BANNER = "compatibility_banner"
    const val AUTH_REVOKED_BANNER = "auth_revoked_banner"
    const val DEGRADED_SYNC_NOTICE = "degraded_sync_notice"

    const val CHAT_DRAWER_BUTTON = "chat_drawer_button"
    const val CHAT_CANVAS_TOGGLE = "chat_canvas_toggle"
    const val CHAT_INPUT_FIELD = "chat_input_field"
    const val CHAT_SEND_BUTTON = "chat_send_button"
    const val CHAT_VOICE_BUTTON = "chat_voice_button"
    const val CHAT_HOST_ONLY_NOTICE = "chat_host_only_notice"
    const val CANVAS_PANE = "canvas_pane"
    const val CANVAS_CLOSE_BUTTON = "canvas_close_button"
    const val DRAWER_NEW_CHAT = "drawer_new_chat"

    fun chatThreadRow(id: String): String = "chat_thread_$id"

    const val TODO_QUICK_ADD_FIELD = "todo_quick_add_field"
    const val TODO_QUICK_ADD_BUTTON = "todo_quick_add_button"
    const val TODO_DETAIL_DELETE = "todo_detail_delete"
    const val TODO_HOST_ONLY_NOTICE = "todo_host_only_notice"

    fun todoRow(id: String): String = "todo_row_$id"

    fun todoCheckbox(id: String): String = "todo_checkbox_$id"

    fun todoMoveUp(id: String): String = "todo_move_up_$id"

    fun todoMoveDown(id: String): String = "todo_move_down_$id"

    fun todoDelete(id: String): String = "todo_delete_$id"

    const val NOTE_SEARCH_FIELD = "note_search_field"
    const val NOTE_EDIT_BUTTON = "note_edit_button"
    const val NOTE_BODY_EDITOR = "note_body_editor"

    fun noteRow(id: String): String = "note_row_$id"

    fun notePendingBadge(id: String): String = "note_pending_$id"

    const val DOC_SCAN_FAB = "doc_scan_fab"
    const val PENDING_UPLOADS_SECTION = "pending_uploads_section"
    const val DOC_HOST_ONLY_NOTICE = "doc_host_only_notice"

    fun docRow(id: String): String = "doc_row_$id"

    fun pendingUploadRow(id: String): String = "pending_upload_$id"

    const val SETTINGS_OFFLINE_TOGGLE = "settings_offline_toggle"
    const val SETTINGS_BIOMETRIC_TOGGLE = "settings_biometric_toggle"
    const val SETTINGS_SYNC_NOW = "settings_sync_now"
    const val SETTINGS_DRAFT_COPY = "settings_draft_copy"
    const val SETTINGS_DRAFT_DISCARD = "settings_draft_discard"
    const val SETTINGS_SIGN_OUT = "settings_sign_out"
    const val SETTINGS_SIGN_OUT_ALL = "settings_sign_out_all"
    const val SETTINGS_SIGN_OUT_CONFIRM = "settings_sign_out_confirm"
    const val SETTINGS_SIGN_OUT_CANCEL = "settings_sign_out_cancel"
    const val SETTINGS_SWITCH_SERVER = "settings_switch_server"
    const val SETTINGS_SWITCH_SERVER_CONFIRM = "settings_switch_server_confirm"
    const val SETTINGS_SWITCH_SERVER_CANCEL = "settings_switch_server_cancel"
    const val SETTINGS_PRIVACY_POLICY = "settings_privacy_policy"
    const val BIOMETRIC_LOCK_SIGN_OUT = "biometric_lock_sign_out"

    const val SCANNER_SHUTTER_BUTTON = "scanner_shutter_button"
    const val SCANNER_GRANT_PERMISSION = "scanner_grant_permission"
    const val SCANNER_OPEN_SETTINGS = "scanner_open_settings"

    const val VOICE_SEND_BUTTON = "voice_send_button"
    const val VOICE_GRANT_PERMISSION = "voice_grant_permission"

    fun settingsLanguage(lang: AppLanguage): String = "settings_lang_${lang.tag}"

    fun settingsTheme(mode: AppThemeMode): String = "settings_theme_${mode.id}"

    const val ONBOARDING_DEMO_BUTTON = "onboarding_demo_button"
}

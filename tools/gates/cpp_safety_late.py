# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Rules 11 to 17 of tools/gates/cpp_safety.py, run as one call so the main gate stays within the file limit."""

from cpp_safety_alloc import check_allocate_at_least
from cpp_safety_hipmem import check_hip_mem_info
from cpp_safety_lifetime import check_bare_dump, check_chat_reference_members
from cpp_safety_slots import check_recover_all_slots
from cpp_safety_terminal import check_unsanitized_server_text, check_unsanitized_terminal_json
from cpp_safety_tmpname import check_fixed_temp_name
from cpp_safety_winhdr import check_win_header_order


def check_late_rules(rel: str, code: str, source: str) -> list[str]:
    """Problems of rules 11 to 17 for one file: `code` has comments stripped, `source` is the raw text."""
    return [
        *check_bare_dump(rel, code),
        *check_chat_reference_members(rel, code),
        *check_unsanitized_terminal_json(rel, code),
        *check_unsanitized_server_text(rel, source),
        *check_fixed_temp_name(rel, source),
        *check_recover_all_slots(rel, code, source),
        *check_win_header_order(rel, source),
        *check_hip_mem_info(rel, code),
        *check_allocate_at_least(rel, code),
    ]

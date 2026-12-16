# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""GPU shared-memory, wavefront barrier, and collective rules (Rules 7-11) for tools/gates/cpp_safety.py."""

import itertools
import re
from collections.abc import Callable

from cpp_safety_gpu_collective import check_gpu_divergent_collective, needs_gpu_collective_check

GPU_BACKEND_PREFIXES = ("engine/backends/hip/", "engine/backends/cuda/")
HIP_BACKEND_PREFIX = "engine/backends/hip/"
GPU_SUFFIXES = (".hip", ".cu", ".h", ".hpp")

PREPROC_LINE_RE = re.compile(r"^[ \t]*#[^\n]*", re.MULTILINE)
DEVICE_QUAL_RE = re.compile(r"\b__device__\b")
GLOBAL_QUAL_RE = re.compile(r"\b__global__\b")
BARRIER_RE = re.compile(r"\b(?:__syncthreads|lds_sync)\s*\(\s*\)")
WAVE_FENCE_RE = re.compile(
    r"\b(?:__syncthreads|lds_sync|wave_mem_fence|wave_lds_barrier|__builtin_amdgcn_wave_barrier)\s*\(\s*\)"
)
WAVE_BARRIER_RE = re.compile(r"\b__builtin_amdgcn_wave_barrier\s*\(\s*\)")
LDS_USE_RE = re.compile(r"\b__shared__\b|\bc\s*\.\s*sm\b")
LDS_PARAM_RE = re.compile(r"\blds\b")
PRE_WAVE_FENCE_RE = re.compile(
    r"\b__builtin_amdgcn_fence\s*\(\s*(?:__ATOMIC_RELEASE|__ATOMIC_ACQ_REL|__ATOMIC_SEQ_CST)\s*,[^)]*\)\s*;\s*$"
)
POST_WAVE_FENCE_RE = re.compile(
    r"^\s*;\s*__builtin_amdgcn_fence\s*\(\s*(?:__ATOMIC_ACQUIRE|__ATOMIC_ACQ_REL|__ATOMIC_SEQ_CST)\s*,[^)]*\)\s*;"
)
WAVE_PACK_RE = re.compile(r"\bnvfp4_pack_head_wave\s*\(")
WAVE_NORM_RE = re.compile(r"\b\w*norm_head128\w*\s*\(\s*(?P<arg>[A-Za-z_]\w*)\b")
NVFP4_READ_RE = re.compile(r"\b(?:nvfp4_read_val|nvfp4_dot128)\s*\(")
SHARED_DECL_RE = re.compile(r"\b__shared__\b")
RETURN_RE = re.compile(r"\breturn\b")
ARRAY_REF_PARAM_RE = re.compile(r"\(\s*&\s*(?P<name>[A-Za-z_]\w*)\s*\)\s*\[")
IDENT_RE = re.compile(r"[A-Za-z_]\w*")
SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_]\w*$")
CONTROL_FLOW_RE = re.compile(r"\b(?:for|while|if|switch)\b")
TID0_IF_RE = re.compile(r"\bif\s*\(\s*(?:tid|threadIdx\.x|t|lane)\s*==\s*0\s*\)\s*(?:\{|[^;]+;)")
PARAM_QUALS = frozenset({"const", "volatile", "__restrict__", "__restrict", "restrict"})


def is_gpu_backend_file(rel: str) -> bool:
    """Return True for HIP or CUDA backend source/header files covered by Rules 7, 8, and 9."""
    return rel.startswith(GPU_BACKEND_PREFIXES) and rel.endswith(GPU_SUFFIXES)


def needs_gpu_safety(rel: str, code: str) -> bool:
    """Return True when a file may trigger Rules 7-11 and needs GPU safety checks."""
    if needs_gpu_collective_check(rel, code):
        return True
    if not is_gpu_backend_file(rel):
        return False
    has_return_trigger = "__device__" in code and ("__syncthreads" in code or "lds_sync" in code)
    has_hip_wave = rel.startswith(HIP_BACKEND_PREFIX) and "__builtin_amdgcn_wave_barrier" in code
    return has_return_trigger or "__shared__" in code or "nvfp4_pack_head_wave" in code or has_hip_wave


def _extract_func_header(code: str, open_brace: int) -> str:
    paren, start = 0, 0
    for i in range(open_brace - 1, -1, -1):
        ch = code[i]
        if ch == ")":
            paren += 1
        elif ch == "(":
            paren = max(0, paren - 1)
        elif paren == 0 and ch in ";{}":
            start = i + 1
            break
    return PREPROC_LINE_RE.sub("", code[start:open_brace]).strip()


def _extract_param_str(header: str) -> str:
    close_idx = header.rfind(")")
    depth = 0
    for i in range(close_idx, -1, -1):
        ch = header[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                return header[i + 1 : close_idx]
    return ""


def _parse_mutable_params(params_str: str, split_top_args: Callable[[str], list[str]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for raw in split_top_args(params_str):
        param = raw.split("=", 1)[0].strip()
        arr = ARRAY_REF_PARAM_RE.search(param)
        if arr:
            if not re.search(r"\bconst\b", param[: arr.start()]):
                out.append((arr.group("name"), "array"))
            continue
        sigil = max(param.rfind("*"), param.rfind("&"))
        if sigil < 0 or (param[sigil] == "&" and sigil > 0 and param[sigil - 1] == "&"):
            continue
        if re.search(r"\bconst\b", param[:sigil]):
            continue
        tokens = [t for t in IDENT_RE.findall(param[sigil + 1 :]) if t not in PARAM_QUALS]
        if tokens:
            out.append((tokens[-1], "ptr" if param[sigil] == "*" else "ref"))
    return out


def _parse_local_shared(body: str, split_top_args: Callable[[str], list[str]]) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    for m in SHARED_DECL_RE.finditer(body):
        semi = body.find(";", m.end())
        if semi < 0:
            continue
        for decl in split_top_args(body[m.end() : semi]):
            head = decl.split("=", 1)[0].strip()
            is_array = head.endswith("]")
            base = re.sub(r"\[[^\]]*\]", "", head) if is_array else head
            tokens = IDENT_RE.findall(base)
            if tokens:
                out.append((m.start(), tokens[-1], "array" if is_array else "scalar"))
    return out


def _is_written_before(region: str, name: str, kind: str) -> bool:
    n = re.escape(name)
    step = r"(?:\s*(?:\[[^\]]*\]|\.\s*[A-Za-z_]\w*|->\s*[A-Za-z_]\w*))"
    op = r"\s*(?:[+\-*/%&|^]?=(?!=)|\+\+|--)"
    if kind == "ref":
        if re.search(rf"(?<![.>\w]){n}{step}*{op}", region):
            return True
    elif re.search(rf"(?<![.>\w])(?:\*\s*{n}|{n}{step}+){op}", region):
        return True
    return bool(re.search(rf"\batomic\w*\s*\(\s*&?\s*{n}\b", region))


def _reads_shared_var(expr: str, name: str, kind: str) -> bool:
    n = re.escape(name)
    if kind in ("ptr", "array"):
        return bool(re.search(rf"(?<![.>\w]){n}\s*(?:\[|->)|(?<!\w)\*\s*\(?\s*{n}\b", expr))
    if kind == "ref":
        return bool(re.search(rf"(?<![.>\w]){n}\s*(?:\.|\[|->)|^\s*{n}\s*$", expr))
    return bool(re.search(rf"(?<![.&>\w]){n}\b", expr))


def _find_unbarriered_capture(tail: str, var: str, active: list[tuple[str, str]]) -> str | None:
    if CONTROL_FLOW_RE.search(tail):
        return None
    assign_re = re.compile(rf"(?<![.>\w]){re.escape(var)}\s*(?:=(?!=)|[\{{\(])(?P<rhs>[^;]+);")
    for m in assign_re.finditer(tail):
        rhs = m.group("rhs")
        for name, kind in active:
            if _reads_shared_var(rhs, name, kind):
                return name
    return None


def _active_shared_vars(
    body: str,
    ret_start: int,
    first_barrier: int,
    last_barrier: int,
    local_shared: list[tuple[int, str, str]],
    mut_params: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    before_first = body[:first_barrier]
    # Function-local __shared__ variables written only after a leading barrier cannot race on re-entry.
    active = [
        (name, kind)
        for pos, name, kind in local_shared
        if pos < ret_start and _is_written_before(before_first, name, "ref" if kind == "scalar" else kind)
    ]
    before_last = body[:last_barrier]
    active.extend((name, kind) for name, kind in mut_params if _is_written_before(before_last, name, kind))
    return active


def _find_return_hazard(
    body: str,
    barriers: list[int],
    local_shared: list[tuple[int, str, str]],
    mut_params: list[tuple[str, str]],
) -> list[tuple[int, str]]:
    hazards: list[tuple[int, str]] = []
    for ret in RETURN_RE.finditer(body):
        semi = body.find(";", ret.end())
        if semi < 0:
            continue
        expr = body[ret.end() : semi].strip()
        if not expr:
            continue
        prior_barriers = [b for b in barriers if b < ret.start()]
        if not prior_barriers:
            continue
        last_barrier = prior_barriers[-1]
        active = _active_shared_vars(body, ret.start(), barriers[0], last_barrier, local_shared, mut_params)
        hit = next((name for name, kind in active if _reads_shared_var(expr, name, kind)), None)
        if hit is None and SIMPLE_IDENT_RE.match(expr):
            hit = _find_unbarriered_capture(body[last_barrier : ret.start()], expr, active)
        if hit is not None:
            hazards.append((ret.start(), hit))
    return hazards


def check_gpu_shared_return(
    rel: str,
    code: str,
    funcs: list[tuple[int, int]],
    split_top_args: Callable[[str], list[str]],
) -> list[str]:
    """Reject __device__ helpers that return a shared-memory read without a trailing barrier."""
    if not is_gpu_backend_file(rel) or "__device__" not in code:
        return []
    if "__syncthreads" not in code and "lds_sync" not in code:
        return []
    problems: list[str] = []
    for open_brace, close_brace in funcs:
        body = code[open_brace + 1 : close_brace]
        barriers = [m.end() for m in BARRIER_RE.finditer(body)]
        if not barriers:
            continue
        header = _extract_func_header(code, open_brace)
        if not DEVICE_QUAL_RE.search(header) or GLOBAL_QUAL_RE.search(header):
            continue
        mut_params = _parse_mutable_params(_extract_param_str(header), split_top_args)
        local_shared = _parse_local_shared(body, split_top_args)
        if not mut_params and not local_shared:
            continue
        for rel_pos, var in _find_return_hazard(body, barriers, local_shared, mut_params):
            line = code.count("\n", 0, open_brace + 1 + rel_pos) + 1
            problems.append(
                f"{rel}:{line}: __device__ helper returns shared-memory read from '{var}' without a trailing "
                "barrier (capture into a local variable and call __syncthreads() before returning)"
            )
    return problems


FUNC_QUALS = frozenset({"__device__", "__global__", "__host__", "__forceinline__", "__inline__", "inline", "static"})


def _extract_func_name(header: str) -> str:
    close_idx = header.rfind(")")
    depth = 0
    for i in range(close_idx, -1, -1):
        ch = header[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                tokens = [t for t in IDENT_RE.findall(header[:i]) if t not in FUNC_QUALS]
                return tokens[-1] if tokens else ""
    return ""


def _barrier_helper_pattern(code: str, funcs: list[tuple[int, int]]) -> re.Pattern[str] | None:
    names: list[str] = []
    for open_brace, close_brace in funcs:
        if not BARRIER_RE.search(code[open_brace + 1 : close_brace]):
            continue
        header = _extract_func_header(code, open_brace)
        if not DEVICE_QUAL_RE.search(header) or GLOBAL_QUAL_RE.search(header):
            continue
        name = _extract_func_name(header)
        if name and name not in names:
            names.append(name)
    if not names:
        return None
    joined = "|".join(re.escape(n) for n in names)
    return re.compile(rf"\b(?:{joined})\s*(?:<[^>;{{}}]*>\s*)?\(")


def _mask_tid0_blocks(seg: str) -> str:
    out = list(seg)
    for m in TID0_IF_RE.finditer(seg):
        if seg[m.end() - 1] == "{":
            depth = 0
            end = len(seg)
            for i in range(m.end() - 1, len(seg)):
                if seg[i] == "{":
                    depth += 1
                elif seg[i] == "}":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
        else:
            end = m.end()
        for i in range(m.start(), end):
            if out[i] != "\n":
                out[i] = " "
    return "".join(out)


def _epoch_bounds(body: str, helper_re: re.Pattern[str] | None) -> list[int]:
    cuts = [m.end() for m in BARRIER_RE.finditer(body)]
    if helper_re is not None:
        cuts.extend(m.end() for m in helper_re.finditer(body))
    return [0, *sorted(cuts), len(body)]


def _war_in_segment(raw_seg: str, read_seg: str, start: int, decl_semi: int, name: str, kind: str) -> int | None:
    read_offset = max(0, decl_semi + 1 - start)
    n = re.escape(name)
    if kind == "array":
        read_pat = rf"(?<![.>\w]){n}\s*\[\s*0\s*\](?!\s*(?:[+\-*/%&|^]?=(?!=)|\+\+|--))"
        write_pat = rf"(?<![.>\w]){n}\s*\[[^\]]*\]\s*(?:[+\-*/%&|^]?=(?!=)|\+\+|--)"
    else:
        read_pat = rf"(?<![.&>\w]){n}\b(?!\s*(?:[+\-*/%&|^]?=(?!=)|\+\+|--|\[))"
        write_pat = rf"(?<![.>\w]){n}\s*(?:[+\-*/%&|^]?=(?!=)|\+\+|--)"
    rm = re.search(read_pat, read_seg[read_offset:])
    if rm is None:
        return None
    read_end = read_offset + rm.end()
    wm = re.search(write_pat, raw_seg[read_end:])
    return start + read_end + wm.start() if wm is not None else None


def _find_war_hazards(
    body: str,
    cuts: list[int],
    local_shared: list[tuple[int, str, str]],
) -> list[tuple[int, str]]:
    hazards: list[tuple[int, str]] = []
    for start, end in itertools.pairwise(cuts):
        raw_seg = body[start:end]
        read_seg = _mask_tid0_blocks(raw_seg)
        for decl_pos, name, kind in local_shared:
            decl_semi = body.find(";", decl_pos)
            if end <= decl_semi + 1:
                continue
            pos = _war_in_segment(raw_seg, read_seg, start, decl_semi, name, kind)
            if pos is not None:
                hazards.append((pos, name))
    return hazards


def check_gpu_shared_war(
    rel: str,
    code: str,
    funcs: list[tuple[int, int]],
    split_top_args: Callable[[str], list[str]],
) -> list[str]:
    """Reject GPU functions that write a local __shared__ variable after an unguarded read in the same barrier epoch."""
    if not is_gpu_backend_file(rel) or "__shared__" not in code:
        return []
    helper_re = _barrier_helper_pattern(code, funcs)
    problems: list[str] = []
    for open_brace, close_brace in funcs:
        body = code[open_brace + 1 : close_brace]
        if "__shared__" not in body:
            continue
        header = _extract_func_header(code, open_brace)
        if not DEVICE_QUAL_RE.search(header) and not GLOBAL_QUAL_RE.search(header):
            continue
        local_shared = _parse_local_shared(body, split_top_args)
        if not local_shared:
            continue
        cuts = _epoch_bounds(body, helper_re)
        for rel_pos, var in _find_war_hazards(body, cuts, local_shared):
            line = code.count("\n", 0, open_brace + 1 + rel_pos) + 1
            problems.append(
                f"{rel}:{line}: GPU function writes to __shared__ '{var}' after an unguarded read in the same "
                f"barrier epoch (call __syncthreads() before reusing '{var}')"
            )
    return problems


def _src_written_in_epoch(before: str, src: str) -> bool:
    if any(m.group("arg") == src for m in WAVE_NORM_RE.finditer(before)):
        return True
    return _is_written_before(before, src, "ptr")


def _wave_pack_hazards(body: str) -> list[tuple[int, str]]:
    cuts = [0, *(m.end() for m in WAVE_FENCE_RE.finditer(body)), len(body)]
    hazards: list[tuple[int, str]] = []
    for start, end in itertools.pairwise(cuts):
        seg = body[start:end]
        for pm in WAVE_PACK_RE.finditer(seg):
            arg_m = re.match(r"\s*([A-Za-z_]\w*)\s*,", seg[pm.end() :])
            if arg_m and _src_written_in_epoch(seg[: pm.start()], arg_m.group(1)):
                hazards.append(
                    (
                        start + pm.start(),
                        f"cross-lane nvfp4_pack_head_wave('{arg_m.group(1)}') reads buffer written earlier in the "
                        "same wave without a fence (call wave_mem_fence() or __syncthreads() first)",
                    )
                )
            if NVFP4_READ_RE.search(seg[pm.end() :]):
                hazards.append(
                    (
                        start + pm.start(),
                        "cross-lane NVFP4 read follows nvfp4_pack_head_wave() in the same epoch without a fence "
                        "(call wave_mem_fence() or __syncthreads() first)",
                    )
                )
    return hazards


def check_gpu_wave_pack_fence(rel: str, code: str, funcs: list[tuple[int, int]]) -> list[str]:
    """Reject cross-lane NVFP4 wave packs without a fence after prior writes or before subsequent reads."""
    if not is_gpu_backend_file(rel) or "nvfp4_pack_head_wave" not in code:
        return []
    problems: list[str] = []
    for open_brace, close_brace in funcs:
        body = code[open_brace + 1 : close_brace]
        if "nvfp4_pack_head_wave" not in body:
            continue
        header = _extract_func_header(code, open_brace)
        if not DEVICE_QUAL_RE.search(header) and not GLOBAL_QUAL_RE.search(header):
            continue
        for rel_pos, msg in _wave_pack_hazards(body):
            line = code.count("\n", 0, open_brace + 1 + rel_pos) + 1
            problems.append(f"{rel}:{line}: {msg}")
    return problems


def _is_wave_barrier_fenced(body: str, start: int, end: int) -> bool:
    return bool(PRE_WAVE_FENCE_RE.search(body[:start])) and bool(POST_WAVE_FENCE_RE.match(body[end:]))


def check_gpu_wave_lds_fence(rel: str, code: str, funcs: list[tuple[int, int]]) -> list[str]:
    """Reject bare __builtin_amdgcn_wave_barrier() inside HIP functions touching __shared__/LDS memory (Rule 11)."""
    if not (rel.startswith(HIP_BACKEND_PREFIX) and rel.endswith(GPU_SUFFIXES)):
        return []
    if "__builtin_amdgcn_wave_barrier" not in code:
        return []
    problems: list[str] = []
    for open_brace, close_brace in funcs:
        body = code[open_brace + 1 : close_brace]
        if "__builtin_amdgcn_wave_barrier" not in body:
            continue
        header = _extract_func_header(code, open_brace)
        if not DEVICE_QUAL_RE.search(header) and not GLOBAL_QUAL_RE.search(header):
            continue
        if not LDS_USE_RE.search(body) and not LDS_PARAM_RE.search(_extract_param_str(header)):
            continue
        for m in WAVE_BARRIER_RE.finditer(body):
            if not _is_wave_barrier_fenced(body, m.start(), m.end()):
                line = code.count("\n", 0, open_brace + 1 + m.start()) + 1
                problems.append(
                    f"{rel}:{line}: bare __builtin_amdgcn_wave_barrier() in HIP LDS function without "
                    "release/acquire wavefront fences (use wave_lds_barrier() or bracket with "
                    '__builtin_amdgcn_fence(__ATOMIC_RELEASE/ACQUIRE, "wavefront"))'
                )
    return problems


def check_gpu_safety(
    rel: str,
    code: str,
    funcs: list[tuple[int, int]],
    split_top_args: Callable[[str], list[str]],
) -> list[str]:
    """Run all GPU barrier and collective rules (Rules 7, 8, 9, 10, and 11) on one file."""
    return [
        *check_gpu_shared_return(rel, code, funcs, split_top_args),
        *check_gpu_shared_war(rel, code, funcs, split_top_args),
        *check_gpu_wave_pack_fence(rel, code, funcs),
        *check_gpu_divergent_collective(rel, code),
        *check_gpu_wave_lds_fence(rel, code, funcs),
    ]

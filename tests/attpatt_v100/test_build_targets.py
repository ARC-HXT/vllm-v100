# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which flash-attention kernels setup.py asks CMake to build for a given
TORCH_CUDA_ARCH_LIST (tools/cuda_arch_targets.py). CPU only: no vLLM import."""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "cuda_arch_targets.py"


def _load():
    spec = importlib.util.spec_from_file_location("cuda_arch_targets", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "arch_list",
    ["7.0", "7.5", "7.0 7.5", "7.0;7.5+PTX", "7.0,7.5", "Volta", "Volta;Turing"],
)
def test_volta_turing_only_builds_skip_flash_attention_kernels(arch_list):
    # FA2 needs sm80+ and FA3 sm90a (vllm-flash-attn CMakeLists: FA2_ARCHS
    # "8.0+PTX", FA3_ARCHS "9.0a"); below that both arch lists are empty.
    assert _load().builds_sm80_or_newer(arch_list) is False


@pytest.mark.parametrize(
    "arch_list",
    ["8.0", "7.0;8.0", "8.6+PTX", "9.0a", "12.0f", "10.0 12.0", "Ampere", "Hopper"],
)
def test_any_sm80_arch_keeps_flash_attention_kernels(arch_list):
    assert _load().builds_sm80_or_newer(arch_list) is True


@pytest.mark.parametrize("arch_list", [None, "", "  ", "Something+Else"])
def test_unknown_or_unset_arch_list_keeps_upstream_behaviour(arch_list):
    # Unset means torch picks the archs (local GPU or its default list); an unknown
    # token cannot be ranked. Both keep the upstream behaviour of building FA.
    assert _load().builds_sm80_or_newer(arch_list) is True


def test_attpatt_v100_ops_cmake_matches_build_ops_sources():
    """CMake ATTPATT_V100_OPS_SOURCES must stay 100% isomorphic to build_ops.py."""
    import re

    repo_root = Path(__file__).resolve().parents[2]
    cmake_path = repo_root / "cmake" / "external_projects" / "attpatt_v100_ops.cmake"
    build_ops_path = repo_root / "tools" / "attpatt_v100_build_ops.py"
    wheel_yml_path = repo_root / ".github" / "workflows" / "attpatt-v100-wheel.yml"

    cmake_text = cmake_path.read_text(encoding="utf-8")
    m = re.search(
        r"set\s*\(\s*ATTPATT_V100_OPS_SOURCES\s+([^)]+)\)",
        cmake_text,
        re.MULTILINE,
    )
    assert m is not None, "ATTPATT_V100_OPS_SOURCES not found in cmake file"
    cmake_sources = {tok.strip() for tok in m.group(1).split() if tok.strip()}

    ops_dir = repo_root / "csrc" / "attpatt_v100" / "ops"
    glob_sources = {
        p.relative_to(repo_root).as_posix()
        for ext in ("*.cu", "*.cpp")
        for p in ops_dir.glob(ext)
    }
    volta_core_sources = {
        f"third_party/volta-bf16/volta_bf16/core/{name}"
        for name in ("pack.cu", "act_pack.cu", "epilogue.cu")
    }
    expected_sources = glob_sources | volta_core_sources
    assert cmake_sources == expected_sources, (
        f"CMake vs build_ops drift: "
        f"only_in_cmake={sorted(cmake_sources - expected_sources)}, "
        f"only_in_glob={sorted(expected_sources - cmake_sources)}"
    )

    # Visibility & CI audit gates must stay wired on both build chains.
    assert "-fvisibility=hidden" in cmake_text
    build_ops_text = build_ops_path.read_text(encoding="utf-8")
    assert "-fvisibility=hidden" in build_ops_text
    assert "ATTPATT_V100_REQUIRE_NVDISASM" in build_ops_text
    wheel_yml_text = wheel_yml_path.read_text(encoding="utf-8")
    verify_idx = wheel_yml_text.index("Verify native SM70 code and record provenance")
    sass_idx = wheel_yml_text.index("sass_audit.py", verify_idx)
    assert "set -o pipefail" in wheel_yml_text[verify_idx:sass_idx]

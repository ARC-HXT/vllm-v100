#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile & link csrc/attpatt_v100/ops/*.{cu,cpp} into a standalone loadable sm_70 shared library
(libattpatt_v100_ops.so) loadable via torch.ops.load_library(...) on V100 without local/remote nvcc.

Enforces the sm_70 ptxas & SASS gate:
- 0 spill stores and 0 spill loads for every entry kernel
- static shared memory <= 48 KiB
- cuobjdump confirms sm_70 cubin is embedded
- sass_audit confirms 0 STL and 0 LDL instructions when nvdisasm is available
"""
import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig

SMEM_LIMIT = 48 * 1024
_ENTRY = re.compile(r"Compiling entry function '([^']+)' for 'sm_\d+'")
_FRAME = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
_REGS = re.compile(r"Used (\d+) registers")
_SMEM = re.compile(r"(\d+) bytes smem")


def parse_ptxas(text: str):
    out, cur = {}, None
    for line in text.splitlines():
        m = _ENTRY.search(line)
        if m:
            cur = m.group(1)
            out[cur] = dict(registers=0, smem=0, stack=0, spill_stores=0, spill_loads=0)
            continue
        if cur is None:
            continue
        m = _FRAME.search(line)
        if m:
            out[cur].update(stack=int(m.group(1)), spill_stores=int(m.group(2)), spill_loads=int(m.group(3)))
            continue
        m = _REGS.search(line)
        if m:
            s = _SMEM.search(line)
            out[cur].update(registers=int(m.group(1)), smem=int(s.group(1)) if s else 0)
    return out


def demangle(names):
    tool = shutil.which("cu++filt") or shutil.which("c++filt")
    if not tool or not names:
        return {n: n for n in names}
    out = subprocess.run([tool], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
    return dict(zip(names, out)) if len(out) == len(names) else {n: n for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--torch-include", required=True)
    ap.add_argument("--volta-bf16-core", default=None)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--lib-name", default="libattpatt_v100_ops.so")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    obj_dir = os.path.join(args.out_dir, "_obj")
    os.makedirs(obj_dir, exist_ok=True)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    volta_core_dir = (
        os.path.abspath(args.volta_bf16_core)
        if args.volta_bf16_core
        else os.path.join(repo_root, "third_party", "volta-bf16", "volta_bf16", "core")
    )
    volta_core_cus = [
        os.path.join(volta_core_dir, name)
        for name in ("pack.cu", "act_pack.cu", "epilogue.cu")
    ]
    missing_core = [p for p in volta_core_cus if not os.path.isfile(p)]
    if missing_core:
        print(
            f"Missing volta-bf16 core sources: {missing_core} "
            "(run: git submodule update --init third_party/volta-bf16)",
            file=sys.stderr,
        )
        return 1

    cuda_home = os.environ.get("CUDA_HOME") or os.path.dirname(os.path.dirname(shutil.which("nvcc")))
    py_inc = sysconfig.get_paths()["include"]
    includes = [
        f"-I{args.src_dir}",
        f"-I{volta_core_dir}",
        f"-I{args.torch_include}",
        f"-I{os.path.join(args.torch_include, 'torch', 'csrc', 'api', 'include')}",
        f"-I{cuda_home}/include",
        f"-I{py_inc}",
    ]
    common_defs = [
        "-D_GLIBCXX_USE_CXX11_ABI=1",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        "-DUSE_CUDA",
    ]

    cu_files = sorted(glob.glob(os.path.join(args.src_dir, "*.cu")))
    cpp_files = sorted(glob.glob(os.path.join(args.src_dir, "*.cpp")))
    if not cu_files and not cpp_files:
        print(f"No source files in {args.src_dir}", file=sys.stderr)
        return 1
    # Compile ONLY volta_bf16/core/{pack,act_pack,epilogue}.cu (never train_kernels/torch/sm75).
    volta_core_abs = {os.path.abspath(p) for p in volta_core_cus}
    all_sources = [(p, os.path.basename(p)) for p in cu_files + cpp_files]
    for p in volta_core_cus:
        all_sources.append((p, f"volta_bf16_core_{os.path.basename(p)}"))

    def compile_src(item):
        path, label = item
        obj = os.path.join(obj_dir, label + ".o")
        is_volta_core = os.path.abspath(path) in volta_core_abs
        if path.endswith(".cu"):
            inc_flags = [f"-I{volta_core_dir}", f"-I{cuda_home}/include"] if is_volta_core else includes
            def_flags = [] if is_volta_core else common_defs
            cmd = [
                "nvcc", "-c", path, "-o", obj,
                "-std=c++20",
                "-O3",
                "--ftz=false",
                "--prec-div=true",
                "--prec-sqrt=true",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-gencode=arch=compute_70,code=sm_70",
                "--compiler-options", "-fPIC,-O3,-fvisibility=hidden",
                "-Xptxas", "-v",
                *def_flags,
                *inc_flags,
            ]
        else:
            cmd = [
                "g++", "-c", path, "-o", obj,
                "-std=c++20", "-O3", "-fPIC", "-fvisibility=hidden",
                *common_defs,
                *includes,
            ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        log = r.stderr + r.stdout
        return dict(src=label, obj=obj, rc=r.returncode, log=log, kernels=parse_ptxas(log))

    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(compile_src, all_sources))

    failed = [r for r in results if r["rc"] != 0]
    for r in failed:
        print(f"COMPILE FAILED {r['src']}:\n{r['log']}", file=sys.stderr)
    if failed:
        return 1

    all_mangled = sorted({k for r in results for k in r["kernels"]})
    names = demangle(all_mangled)
    rows, viols = [], []
    for r in results:
        for mangled, k in sorted(r["kernels"].items()):
            fn = names[mangled]
            v = []
            if k["spill_stores"] or k["spill_loads"]:
                v.append(f"spill {k['spill_stores']}/{k['spill_loads']} B")
            if k["smem"] > SMEM_LIMIT:
                v.append(f"static smem {k['smem']} B > {SMEM_LIMIT}")
            if v:
                viols.append((r["src"], fn, v))
            rows.append(dict(src=r["src"], function=fn, mangled=mangled, **k, violations=v))

    lines = [
        "| file | kernel | regs | smem B | stack B | spill st/ld B | gate |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for x in rows:
        g = "ok" if not x["violations"] else "FAIL: " + "; ".join(x["violations"])
        lines.append(
            f"| {x['src']} | `{x['function'][:90]}` | {x['registers']} | {x['smem']} | "
            f"{x['stack']} | {x['spill_stores']}/{x['spill_loads']} | {g} |"
        )
    table = "\n".join(lines) + "\n"
    print(table)
    with open(os.path.join(args.out_dir, "ptxas-report.md"), "w") as f:
        f.write(table)
    with open(os.path.join(args.out_dir, "ptxas-report.json"), "w") as f:
        json.dump(dict(rows=rows), f, indent=2)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("## V100 CUDA Ops (sm_70, ptxas -v)\n\n" + table)

    # Link standalone .so loadable via torch.ops.load_library (undefined torch/c10 symbols resolve against loaded libtorch)
    so_path = os.path.join(args.out_dir, args.lib_name)
    objs = [r["obj"] for r in results]
    link_cmd = [
        "nvcc", "-shared", "-o", so_path,
        *objs,
        "-gencode=arch=compute_70,code=sm_70",
        "-L" + os.path.join(cuda_home, "lib64"),
        "-lcudart",
        "-lcublas",
        "-lcublasLt",
        "-Xlinker", "--allow-shlib-undefined",
    ]
    lr = subprocess.run(link_cmd, capture_output=True, text=True)
    if lr.returncode != 0:
        print(f"LINK FAILED:\n{lr.stderr}\n{lr.stdout}", file=sys.stderr)
        return 1

    def _cleanup_unqualified_so() -> None:
        for p in (so_path, os.path.join(args.out_dir, "SHA256SUMS")):
            if os.path.exists(p):
                os.remove(p)

    # Verify sm_70 cubin embedded
    elf = subprocess.run(["cuobjdump", "--list-elf", so_path], capture_output=True, text=True)
    if elf.returncode != 0 or "sm_70" not in elf.stdout:
        print(f"SM70 VERIFY FAILED:\n{elf.stdout}\n{elf.stderr}", file=sys.stderr)
        _cleanup_unqualified_so()
        return 1
    with open(os.path.join(args.out_dir, "elf.txt"), "w") as f:
        f.write(elf.stdout)

    # Run cuobjdump -sass 0-STL/0-LDL/0-FTZ audit via volta-bf16 sass_audit.py
    sass_audit_py = os.path.join(
        repo_root, "third_party", "volta-bf16", "tools", "sass_audit.py"
    )
    nvdisasm = shutil.which("nvdisasm") or (
        os.path.join(cuda_home, "bin", "nvdisasm")
        if os.path.isfile(os.path.join(cuda_home, "bin", "nvdisasm"))
        else None
    )
    require_nvdisasm = (
        os.environ.get("CI", "").strip().lower() in ("1", "true", "yes")
        or os.environ.get("ATTPATT_V100_REQUIRE_NVDISASM", "").strip().lower()
        in ("1", "true", "yes")
    )
    if os.path.isfile(sass_audit_py) and nvdisasm:
        env = os.environ.copy()
        env["PATH"] = os.path.join(cuda_home, "bin") + os.pathsep + env.get("PATH", "")
        sa = subprocess.run(
            [sys.executable, sass_audit_py, "--binary", so_path, "--require-arch", "sm_70"],
            capture_output=True,
            text=True,
            env=env,
        )
        with open(os.path.join(args.out_dir, "sass-audit.txt"), "w") as f:
            f.write(sa.stdout + sa.stderr)
        print(sa.stdout, end="")
        if sa.returncode != 0:
            print(f"SASS AUDIT FAILED:\n{sa.stderr}\n{sa.stdout}", file=sys.stderr)
            _cleanup_unqualified_so()
            return 1
    elif require_nvdisasm:
        print(
            f"SASS AUDIT REQUIRED (CI/ATTPATT_V100_REQUIRE_NVDISASM) BUT MISSING: "
            f"script={os.path.isfile(sass_audit_py)}, nvdisasm={nvdisasm}",
            file=sys.stderr,
        )
        _cleanup_unqualified_so()
        return 1
    else:
        print(
            f"NOTE: skipping sass_audit (script={os.path.isfile(sass_audit_py)}, "
            f"nvdisasm={nvdisasm})",
            file=sys.stderr,
        )

    shutil.rmtree(obj_dir, ignore_errors=True)
    if viols:
        for s, fn, v in viols:
            print(f"GATE FAILED {s} {fn}: {'; '.join(v)}", file=sys.stderr)
        _cleanup_unqualified_so()
        return 1

    # Record SHA256 only after all gates pass
    with open(so_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(args.out_dir, "SHA256SUMS"), "w") as f:
        f.write(f"{sha}  {args.lib_name}\n")
    print(f"Built {so_path} sha256={sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for the V100 Roofline bottleneck discovery framework."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.attpatt_v100.kernel_suite import ALL_FAMILIES, run_kernel_suite
from benchmarks.attpatt_v100.report import (
    compare_reports,
    render_e2e_markdown,
    render_kernel_markdown,
    save_json,
)
from benchmarks.attpatt_v100.roofline import (
    V100_SXM2_DEFAULT,
    HardwareCeiling,
    calibrate_hardware_ceiling,
)


def _load_or_calibrate(hw_json: str | None, skip_cal: bool) -> HardwareCeiling:
    if hw_json:
        return HardwareCeiling.from_dict(
            json.loads(Path(hw_json).read_text(encoding="utf-8"))
        )
    if skip_cal:
        return V100_SXM2_DEFAULT
    return calibrate_hardware_ceiling()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m benchmarks.attpatt_v100",
        description="V100 Roofline bottleneck discovery & attribution framework.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Measure live GPU HBM & TC ceilings.")
    p_cal.add_argument("--out", default="", help="Optional output JSON path.")

    p_k = sub.add_parser("kernels", help="Run cold-L2 kernel suite across V100 ops.")
    p_k.add_argument(
        "--families",
        default="all",
        help=f"Comma-separated families or 'all' ({','.join(ALL_FAMILIES)}).",
    )
    p_k.add_argument("--hw-json", default="", help="Reuse saved calibration JSON.")
    p_k.add_argument("--no-calibrate", action="store_true")
    p_k.add_argument("--out-json", default="", help="Write raw JSON report.")
    p_k.add_argument("--out-md", default="", help="Write Markdown report.")

    p_e = sub.add_parser("e2e", help="Run whole-model E2E Roofline + dispatch audit.")
    p_e.add_argument("--model", required=True, help="Local HF model directory.")
    p_e.add_argument("--cases", default="", help="Comma-separated case names.")
    p_e.add_argument("--max-model-len", type=int, default=16384)
    p_e.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p_e.add_argument("--max-num-seqs", type=int, default=64)
    p_e.add_argument("--enable-prefix-caching", action="store_true")
    p_e.add_argument("--enforce-eager", action="store_true")
    p_e.add_argument("--is-dlm", action="store_true")
    p_e.add_argument("--profile-dir", default="", help="Optional Chrome trace dir.")
    p_e.add_argument("--hw-json", default="", help="Reuse saved calibration JSON.")
    p_e.add_argument("--no-calibrate", action="store_true")
    p_e.add_argument("--out-json", default="", help="Write raw JSON report.")
    p_e.add_argument("--out-md", default="", help="Write Markdown report.")

    p_c = sub.add_parser("compare", help="Compare two JSON reports (before vs after).")
    p_c.add_argument("base_json")
    p_c.add_argument("new_json")
    p_c.add_argument("--out-md", default="")

    args = ap.parse_args(argv)

    if args.cmd == "calibrate":
        hw = calibrate_hardware_ceiling()
        print(json.dumps(hw.to_dict(), indent=2))
        if args.out:
            save_json(args.out, hw.to_dict())
        return

    if args.cmd == "kernels":
        hw = _load_or_calibrate(args.hw_json or None, args.no_calibrate)
        fams = None if args.families == "all" else [f.strip() for f in args.families.split(",") if f.strip()]
        rep = run_kernel_suite(hw, families=fams)
        md = render_kernel_markdown(rep)
        if args.out_json:
            save_json(args.out_json, rep)
        if args.out_md:
            p_md = Path(args.out_md)
            p_md.parent.mkdir(parents=True, exist_ok=True)
            p_md.write_text(md, encoding="utf-8")
        print("\n" + md)
        return

    if args.cmd == "e2e":
        from benchmarks.attpatt_v100.e2e_profiler import run_e2e_profile

        hw = _load_or_calibrate(args.hw_json or None, args.no_calibrate)
        cases = [c.strip() for c in args.cases.split(",") if c.strip()] or None
        rep = run_e2e_profile(
            args.model,
            hw,
            case_names=cases,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_num_seqs,
            enable_prefix_caching=args.enable_prefix_caching,
            enforce_eager=args.enforce_eager,
            profile_dir=args.profile_dir or None,
            is_dlm=args.is_dlm,
        )
        md = render_e2e_markdown(rep)
        if args.out_json:
            save_json(args.out_json, rep)
        if args.out_md:
            p_md = Path(args.out_md)
            p_md.parent.mkdir(parents=True, exist_ok=True)
            p_md.write_text(md, encoding="utf-8")
        print("\n" + md)
        return

    if args.cmd == "compare":
        base = json.loads(Path(args.base_json).read_text(encoding="utf-8"))
        new = json.loads(Path(args.new_json).read_text(encoding="utf-8"))
        md = compare_reports(base, new)
        if args.out_md:
            p_md = Path(args.out_md)
            p_md.parent.mkdir(parents=True, exist_ok=True)
            p_md.write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()

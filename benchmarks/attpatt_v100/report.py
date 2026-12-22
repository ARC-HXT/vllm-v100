# SPDX-License-Identifier: Apache-2.0
"""Markdown/JSON report rendering and before/after gap-reduction comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def render_kernel_markdown(report: dict[str, Any]) -> str:
    """Render a kernel-suite report into a concise, gap-ranked Markdown view."""
    hw = report["hardware"]
    cases: list[dict[str, Any]] = report["cases"]
    lines = [
        f"# V100 Kernel Bottleneck Report ({report.get('vllm_version', 'unknown')})",
        "",
        f"- **Device**: `{hw['device_name']}` (CC {hw['compute_capability']}, "
        f"{hw['sm_count']} SMs, {hw['vram_gib']} GiB, L2 {hw['l2_bytes'] // 1024} KiB)",
        f"- **Ceilings**: Real **`{hw['bw_real_gbps']} GB/s` / `{hw['tc_real_tflops']} TF`** "
        f"| Nameplate `{hw['bw_raw_gbps']} GB/s` / `{hw['tc_raw_tflops']} TF`",
        "",
        "## 1. Top Bottlenecks Ranked by Real Roofline Gap (`gap_real_us`)",
        "",
        "| Family | Case | Bound | Actual (us) | Roof Real (us) | **Gap Real (us)** | "
        "**Eff Real** | Eff Raw | Achieved | Spread |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    ok_cases = [c for c in cases if c.get("status") == "OK"]
    ranked = sorted(ok_cases, key=lambda c: c["gap_real_us"], reverse=True)
    for c in ranked[:20]:
        lines.append(_fmt_kernel_row(c))

    lines.extend(
        [
            "",
            "## 2. Lowest-Efficiency Kernels Ranked by `eff_real` (Ascending)",
            "",
            "| Family | Case | Bound | Actual (us) | Roof Real (us) | **Gap Real (us)** | "
            "**Eff Real** | Eff Raw | Achieved | Spread |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in sorted(ok_cases, key=lambda c: c["eff_real_pct"])[:20]:
        lines.append(_fmt_kernel_row(c))

    lines.extend(["", "## 3. Full Results by Operator Family", ""])
    families: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        families.setdefault(c["family"], []).append(c)

    for fam, items in families.items():
        ok_f = [x for x in items if x.get("status") == "OK"]
        avg_eff = (
            sum(x["eff_real_pct"] for x in ok_f) / len(ok_f) if ok_f else 0.0
        )
        lines.append(f"### `{fam}` ({len(ok_f)}/{len(items)} OK, mean eff_real={avg_eff:.1f}%)")
        lines.append("")
        lines.append(
            "| Case | Bound | Actual (us) | Roof Real (us) | Gap Real (us) | "
            "Eff Real | Eff Raw | Achieved | Note |"
        )
        lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for c in items:
            if c.get("status") != "OK":
                lines.append(
                    f"| `{c['case']}` | - | - | - | - | - | - | - | "
                    f"{c.get('status')}: {c.get('error', '')} |"
                )
                continue
            note = c.get("note", "")
            lines.append(
                f"| `{c['case']}` | {c['bound_real']} | {c['median_us']:.2f} | "
                f"{c['roof_real_us']:.2f} | {c['gap_real_us']:+.2f} | "
                f"**{c['eff_real_pct']:.1f}%** | {c['eff_raw_pct']:.1f}% | "
                f"{c['achieved_str']} | {note} |"
            )
        lines.append("")

    return "\n".join(lines)


def _fmt_kernel_row(c: dict[str, Any]) -> str:
    return (
        f"| `{c['family']}` | `{c['case']}` | {c['bound_real']} | "
        f"{c['median_us']:.2f} | {c['roof_real_us']:.2f} | "
        f"**{c['gap_real_us']:+.2f}** | **{c['eff_real_pct']:.1f}%** | "
        f"{c['eff_raw_pct']:.1f}% | {c['achieved_str']} | {c['spread_pct']:.1f}% |"
    )


def render_e2e_markdown(report: dict[str, Any]) -> str:
    """Render an E2E model profiling report with dispatch alarms."""
    hw = report["hardware"]
    lines = [
        f"# V100 E2E Bottleneck Report: `{report['model_name']}`",
        "",
        f"- **vLLM**: `{report.get('vllm_version', 'unknown')}` | "
        f"**Ceilings**: Real `{hw['bw_real_gbps']} GB/s` / `{hw['tc_real_tflops']} TF`",
        "",
        "| Case | Phase | Wall (ms) | Roof Real (ms) | **Gap Real (ms)** | "
        "**Eff Real** | Eff Raw | Host Bubble | Custom GPU% | Alarms |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for c in report["cases"]:
        if c.get("status") != "OK":
            lines.append(
                f"| `{c['case']}` | {c.get('phase', '-')} | - | - | - | - | - | - | - | "
                f"ERR: {c.get('error', '')[:40]} |"
            )
            continue
        attr = c.get("attribution") or {}
        bubble = (
            f"{attr.get('host_bubble_ms', 0.0):.2f}ms ({attr.get('host_bubble_pct', 0.0):.1f}%)"
            if attr
            else "-"
        )
        cust = f"{attr.get('v100_custom_pct', 0.0):.1f}%" if attr else "-"
        alarms = len(attr.get("fallback_alarms", [])) if attr else 0
        lines.append(
            f"| `{c['case']}` | {c['phase']} | {c['wall_ms']:.2f} | "
            f"{c['roof_real_ms']:.2f} | **{c['gap_real_ms']:+.2f}** | "
            f"**{c['eff_real_pct']:.1f}%** | {c['eff_raw_pct']:.1f}% | "
            f"{bubble} | {cust} | {alarms} |"
        )

    for c in report["cases"]:
        attr = c.get("attribution")
        if not attr:
            continue
        lines.extend(["", f"### Case `{c['case']}` Bucket & Fallback Breakdown", ""])
        lines.append("| Bucket | ms/step | % GPU | calls/step |")
        lines.append("| :--- | ---: | ---: | ---: |")
        for bname, info in attr["buckets"].items():
            lines.append(
                f"| `{bname}` | {info['ms_per_step']:.3f} | "
                f"{info['pct_gpu']:.1f}% | {info['calls_per_step']:.1f} |"
            )
        if attr["fallback_alarms"]:
            lines.extend(["", "**Silent-Fallback / Unexpected Overhead Alarms:**"])
            for al in attr["fallback_alarms"]:
                lines.append(
                    f"- `{al['bucket']}` ({al['pct_gpu']:.1f}% GPU, "
                    f"{al['ms_per_step']:.3f} ms/step, {al['calls_per_step']:.1f} calls): "
                    f"`{al['name']}`"
                )
        if c.get("alt_roof_real_ms") is not None:
            alt_eff = 100.0 * c["alt_roof_real_ms"] / max(c["wall_ms"], 1e-9)
            lines.append(
                f"\n- **Alt lower bound** ({c.get('alt_note', '')}): "
                f"`{c['alt_roof_real_ms']:.2f} ms` -> eff `{alt_eff:.1f}%`"
            )

    return "\n".join(lines)


def compare_reports(base: dict[str, Any], new: dict[str, Any]) -> str:
    """Compare two kernel or E2E JSON reports and compute gap reduction."""
    is_e2e = "model_name" in base
    t_key = "wall_ms" if is_e2e else "median_us"
    r_key = "roof_real_ms" if is_e2e else "roof_real_us"
    unit = "ms" if is_e2e else "us"

    def _case_key(c: dict[str, Any]) -> str:
        return c["case"] if is_e2e else f"{c['family']}::{c['case']}"

    b_map = {_case_key(c): c for c in base["cases"] if c.get("status") == "OK"}
    n_map = {_case_key(c): c for c in new["cases"] if c.get("status") == "OK"}

    lines = [
        "# Before vs After Roofline Gap Comparison",
        "",
        f"| Case | Roof ({unit}) | Base ({unit}) | New ({unit}) | "
        "Speedup | Gap Cut% | New Eff Real |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    gap_cuts: list[float] = []
    for k in sorted(set(b_map) & set(n_map)):
        bc, nc = b_map[k], n_map[k]
        roof = nc[r_key]
        bt, nt = bc[t_key], nc[t_key]
        bgap = bt - roof
        ngap = nt - roof
        speedup = bt / max(nt, 1e-9)
        gap_cut = 100.0 * (bgap - ngap) / bgap if bgap > 1e-6 else 0.0
        gap_cuts.append(gap_cut)
        lines.append(
            f"| `{k}` | {roof:.2f} | {bt:.2f} | {nt:.2f} | "
            f"{speedup:.3f}x | **{gap_cut:+.1f}%** | {nc['eff_real_pct']:.1f}% |"
        )

    if gap_cuts:
        mean_cut = sum(gap_cuts) / len(gap_cuts)
        lines.extend(["", f"**Mean Real Roofline Gap Reduction**: **{mean_cut:+.1f}%**"])
    return "\n".join(lines)

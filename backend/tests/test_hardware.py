from __future__ import annotations

from pathlib import Path

from backend.hardware.probe import compute_safe_vram_budget_gb, compute_cpu_ram_budget_gb


def test_vram_budget_24gb_dedicated():
    # 24GB dedicated, not display-attached: 24 - 0.5 - 0 - 0.6 = 22.9
    assert compute_safe_vram_budget_gb(total_vram_gb=24.0, display_attached=False, co_resident_gb=0.0) == 22.9


def test_vram_budget_12gb_display():
    # 12GB display-attached: 12 - 1.75 - 0 - 0.6 = 9.65
    assert compute_safe_vram_budget_gb(total_vram_gb=12.0, display_attached=True, co_resident_gb=0.0) == 9.65


def test_vram_budget_8gb_display():
    # 8GB display-attached: 8 - 1.75 - 0 - 0.6 = 5.65
    assert compute_safe_vram_budget_gb(total_vram_gb=8.0, display_attached=True, co_resident_gb=0.0) == 5.65


def test_cpu_only_budget_8gb_laptop():
    # 8GB available RAM laptop -> 60% = 4.8GB
    assert compute_cpu_ram_budget_gb(8.0) == 4.8

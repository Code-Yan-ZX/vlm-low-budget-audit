"""ScreenSpot-Pro resolution phase-transition sweep (1K -> 4K), exp-2 constants."""

from __future__ import annotations

from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.qwen3_three_domain_anchor import common as base  # noqa: E402

REPO = base.REPO
ROOT = base.ROOT
DATA = Path("/media/disk2/YZX/LMUData/ScreenSpot-Pro")
REVISION = "210e78d3844251110bff86c95835ebd37a6930fa"
PREREG = REPO / "docs/screenspot_resolution_phase_prereg_20261209.md"
HOME = ROOT / "outputs/screenspot_phase"
RUN = HOME / "run_20261209"

BUDGETS = (256, 512, 1024, 2048, 4096)
ROI_GLOBAL = 256
ROI_BUDGETS = tuple(k for k in BUDGETS if k > ROI_GLOBAL)
ROSTER_N = 600
GATE_N = 8
MARGIN = 0.15                     # known-box expansion, fraction of each side
MAX_NEW_TOKENS = 64
BOOT_SEED = base.BOOT_SEED
BOOT_DRAWS = base.BOOT_DRAWS
DEADLINE_SECONDS = 8 * 3600

# Re-exported helpers.
stable_order = base.stable_order
sha256_file = base.sha256_file
read_json = base.read_json
save_json = base.save_json
Journal = base.Journal
TOKEN_PIXELS = base.TOKEN_PIXELS

WHOLE_PROMPT = ("Locate the UI element matching the instruction on this screen.\n"
                "Instruction: {instruction}\n"
                "Answer with the pixel coordinates of its center as two integers: x y")
ROI_PROMPT = ("Image 1 is the whole screen. Image 2 is a zoomed crop of a region of Image 1.\n"
              "Instruction: {instruction}\n"
              "Answer with the pixel coordinates of the center of the target element "
              "measured inside Image 2, as two integers: x y")
# Amendment 2 (docs/screenspot_resolution_phase_amendment_20261210.md): explicit
# normalized convention, identical across arms, single frozen mapping.
WHOLE_PROMPT_NORM = ("Locate the UI element matching the instruction on this screen.\n"
                     "Instruction: {instruction}\n"
                     "Answer with the center coordinates of the element in normalized "
                     "image coordinates, as two integers between 0 and 1000: x y")
ROI_PROMPT_NORM = ("Image 1 is the whole screen. Image 2 is a zoomed crop of a region of Image 1.\n"
                   "Instruction: {instruction}\n"
                   "Answer with the center coordinates of the target element inside "
                   "Image 2, in normalized coordinates of Image 2, as two integers "
                   "between 0 and 1000: x y")
CONVENTIONS = ("processed_dual", "normalized1000")
PROMPTS = {"processed_dual": (WHOLE_PROMPT, ROI_PROMPT),
           "normalized1000": (WHOLE_PROMPT_NORM, ROI_PROMPT_NORM)}

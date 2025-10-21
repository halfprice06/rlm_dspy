from __future__ import annotations

from pathlib import Path
from typing import Sequence

import dspy
from pydantic import BaseModel, Field

import sys


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

if __package__ in {None, ""}:
    if str(CURRENT_DIR) not in sys.path:
        sys.path.append(str(CURRENT_DIR))
    from reporter import save_headnotes_report  # type: ignore[attr-defined]
    from loader import load_opinion_collection  # type: ignore[attr-defined]
else:
    from .reporter import save_headnotes_report
    from .loader import load_opinion_collection

from rlm.rlm_dspy_adapter import configure_dspy_with_rlm

class SingleHeadnote(BaseModel):
    area_of_law: str = Field(..., description="Concise doctrinal label (e.g., Sentencing, First Amendment).")
    headnote: str = Field(..., description="1 to 2 sentence statement of the holding or rule.")
    filename: str = Field(..., description="Opinion filename where this headnote originates.")
    case_name: str | None = Field(default=None, description="Optional case caption for display.")

class HeadnotesForSingleOpinion(BaseModel):
    filename: str = Field(..., description="Opinion filename (e.g., 23-1002_1p24.md).")
    case_name: str | None = Field(default=None, description="Human-readable case caption for section headers.")
    headnotes: list[SingleHeadnote] = Field(..., description="Ordered list of doctrinal headnotes for this opinion.")

class HeadnotesBatch(BaseModel):
    headnotes: list[HeadnotesForSingleOpinion] = Field(..., description="Collection of per-opinion headnote bundles.")

class HeadnotesSignature(dspy.Signature):
    """Extract doctrinal headnotes for each opinion."""

    list_of_opinions: Sequence[tuple[str, str]] = dspy.InputField(
        desc="List of (filename, opinion text) pairs to analyze for headnotes.",
    )
    result: HeadnotesBatch = dspy.OutputField(
        desc="For each opinion, return the filename, optional case_name, and the headnotes collection.",
    )

def main() -> None:
    opinions = load_opinion_collection()
    configure_dspy_with_rlm(
        model="gpt-5-mini",
        provider="openai",
        recursive_model="gpt-5-mini",
        enable_logging=True,
    )
    headnotes_predictor = dspy.Predict(HeadnotesSignature)
    headnotes = headnotes_predictor(list_of_opinions=opinions)
    output_path = Path(__file__).resolve().parents[2] / "reports" / "supreme_court_headnotes.pdf"
    save_headnotes_report(headnotes.result.headnotes, output_path)

if __name__ == "__main__":
    main()

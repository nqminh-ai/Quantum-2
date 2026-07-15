"""Technical report and presentation builders."""

from .report_builder import (
    ReportContext,
    build_final_report_markdown,
    build_presentation_markdown,
    count_pdf_pages,
    render_final_report_pdf,
    render_presentation_pdf,
)
from .vn_competition_brief import (
    VNCompetitionBriefError,
    build_vn_competition_brief,
)

__all__ = [
    "ReportContext",
    "VNCompetitionBriefError",
    "build_final_report_markdown",
    "build_presentation_markdown",
    "build_vn_competition_brief",
    "count_pdf_pages",
    "render_final_report_pdf",
    "render_presentation_pdf",
]

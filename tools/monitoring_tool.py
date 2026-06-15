"""
monitoring_tool.py
------------------
LangChain Tool for analysing system / cloud metrics and producing
operational recommendations.

The user provides current metric values (CPU, memory, disk, etc.) and the
tool returns a structured analysis with actionable recommendations.
"""

import json
import re
import textwrap

from langchain.tools import BaseTool
from langchain_aws import ChatBedrock
from langchain.schema import HumanMessage, SystemMessage
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Thresholds used in the UI for quick colour coding
# ---------------------------------------------------------------------------

STATUS_EMOJI = {
    "HEALTHY":   "✅",
    "WARNING":   "⚠️",
    "CRITICAL":  "🚨",
    "UNKNOWN":   "❓",
}


SYSTEM_PROMPT = textwrap.dedent("""\
    You are a cloud infrastructure monitoring expert and SRE.
    The user will provide a set of system / cloud metrics with their current values.

    Respond with a single JSON object (no markdown fences, pure JSON) with:
      "overall_status"  – ONE of: HEALTHY | WARNING | CRITICAL | UNKNOWN
      "metric_analysis" – list of objects, each with:
                            "metric"     – metric name
                            "value"      – provided value
                            "status"     – HEALTHY | WARNING | CRITICAL
                            "insight"    – one-sentence insight about this metric
      "recommendations" – list of actionable recommendation strings
      "summary"         – 2-4 sentence overall assessment
      "priority_action" – single most important action the team should take right now

    Base thresholds on industry best practices unless context suggests otherwise.
    Be specific, practical, and prioritised by urgency.
""")


# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------

class MonitoringInput(BaseModel):
    metrics: str = Field(
        ...,
        description=(
            "Metrics as free-form text, e.g.: "
            "'CPU: 87%, Memory: 92%, Disk: 45%, Network: 120 Mbps, "
            "Error rate: 2.3%, p99 latency: 4200ms'"
        )
    )


# ---------------------------------------------------------------------------
# LangChain Tool
# ---------------------------------------------------------------------------

class MonitoringAdvisorTool(BaseTool):
    """Analyses infrastructure metrics and provides operational recommendations."""

    name: str = "monitoring_advisor"
    description: str = (
        "Use this tool when the user wants to analyse system metrics, "
        "check infrastructure health, or get recommendations based on "
        "CPU, memory, disk, network, latency, or other operational metrics. "
        "Input: metric values as free-form text. "
        "Output: per-metric analysis, overall health status, and prioritised recommendations."
    )
    args_schema: type[BaseModel] = MonitoringInput

    llm: ChatBedrock = Field(default=None, exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, metrics: str) -> str:
        """Synchronous entry-point called by the LangChain agent."""
        try:
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Analyse these metrics:\n\n{metrics}"),
            ]
            response = self.llm.invoke(messages)
            raw = response.content.strip()

            # Strip optional markdown code fences
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw)
            data = json.loads(raw)

            overall_status   = data.get("overall_status", "UNKNOWN").upper()
            metric_analysis  = data.get("metric_analysis", [])
            recommendations  = data.get("recommendations", [])
            summary          = data.get("summary", "")
            priority_action  = data.get("priority_action", "")

            emoji = STATUS_EMOJI.get(overall_status, "❓")

            # Build per-metric table
            table_rows = []
            for m in metric_analysis:
                status_icon = {
                    "HEALTHY": "✅", "WARNING": "⚠️", "CRITICAL": "🚨"
                }.get(m.get("status", "").upper(), "❓")
                table_rows.append(
                    f"| {m.get('metric','')} | {m.get('value','')} | "
                    f"{status_icon} {m.get('status','')} | {m.get('insight','')} |"
                )

            table_md = (
                "| Metric | Value | Status | Insight |\n"
                "|--------|-------|--------|---------|"
            )
            if table_rows:
                table_md += "\n" + "\n".join(table_rows)

            recs_md = "\n".join(
                f"  {i+1}. {r}" for i, r in enumerate(recommendations)
            ) or "  • No specific recommendations."

            result = (
                f"## {emoji} Monitoring Analysis — Overall: **{overall_status}**\n\n"
                f"### 📋 Summary\n{summary}\n\n"
                f"### 📊 Metric Breakdown\n{table_md}\n\n"
                f"### 🛠️ Recommendations\n{recs_md}\n\n"
                f"### 🎯 Priority Action\n> {priority_action}"
            )
            return result

        except json.JSONDecodeError as exc:
            return (
                f"⚠️ The model returned invalid JSON.\n\nRaw response:\n{raw}\n\n"
                f"Parse error: {exc}"
            )
        except Exception as exc:
            return f"❌ Monitoring analysis failed: {exc}"

    async def _arun(self, metrics: str) -> str:
        return self._run(metrics)

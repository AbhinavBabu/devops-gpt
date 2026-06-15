"""
log_tool.py
-----------
LangChain Tool for analysing application / system logs.

The tool accepts raw log text pasted by the user and asks the Bedrock LLM to:
  • Identify the root cause(s)
  • Suggest concrete fixes
  • Assign an overall severity level  (CRITICAL | HIGH | MEDIUM | LOW | INFO)
"""

import json
import re
import textwrap

from langchain.tools import BaseTool
from langchain_aws import ChatBedrock
from langchain.schema import HumanMessage, SystemMessage
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Severity colour mapping (used in Streamlit via markdown)
# ---------------------------------------------------------------------------

SEVERITY_EMOJI = {
    "CRITICAL": "🔴",
    "HIGH":     "🟠",
    "MEDIUM":   "🟡",
    "LOW":      "🟢",
    "INFO":     "🔵",
}


SYSTEM_PROMPT = textwrap.dedent("""\
    You are a senior SRE / DevOps engineer with deep expertise in log analysis.
    The user will provide raw log output (application, system, or cloud service logs).

    Respond with a single JSON object (no markdown fences, pure JSON) with:
      "severity"    – ONE of: CRITICAL | HIGH | MEDIUM | LOW | INFO
      "root_causes" – list of strings, each describing a distinct root cause
      "fixes"       – list of actionable fix suggestions (numbered steps)
      "summary"     – 2-4 sentence plain-English summary of the analysis
      "keywords"    – list of key log terms / error codes identified

    Be specific, practical, and concise.
""")


# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------

class LogAnalysisInput(BaseModel):
    logs: str = Field(
        ...,
        description="Raw log text to analyse (can be multi-line)."
    )


# ---------------------------------------------------------------------------
# LangChain Tool
# ---------------------------------------------------------------------------

class LogAnalyzerTool(BaseTool):
    """Analyses log output to identify root causes and suggest fixes."""

    name: str = "log_analyzer"
    description: str = (
        "Use this tool when the user wants to analyse logs, debug errors, "
        "or understand what went wrong in a system. "
        "Input: raw log text (copy-paste from terminal, CloudWatch, etc.). "
        "Output: root cause analysis, severity level, and actionable fixes."
    )
    args_schema: type[BaseModel] = LogAnalysisInput

    llm: ChatBedrock = Field(default=None, exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, logs: str) -> str:
        """Synchronous entry-point called by the LangChain agent."""
        try:
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Analyse these logs:\n\n{logs}"),
            ]
            response = self.llm.invoke(messages)
            raw = response.content.strip()

            # Strip optional markdown code fences
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw)
            data = json.loads(raw)

            severity    = data.get("severity", "UNKNOWN").upper()
            root_causes = data.get("root_causes", [])
            fixes       = data.get("fixes", [])
            summary     = data.get("summary", "")
            keywords    = data.get("keywords", [])

            emoji = SEVERITY_EMOJI.get(severity, "⚪")

            # Build human-friendly markdown report
            causes_md = "\n".join(f"  • {c}" for c in root_causes) or "  • None identified"
            fixes_md  = "\n".join(f"  {i+1}. {f}" for i, f in enumerate(fixes)) or "  • None suggested"
            kw_md     = ", ".join(f"`{k}`" for k in keywords) or "—"

            result = (
                f"## {emoji} Log Analysis — Severity: **{severity}**\n\n"
                f"### 📋 Summary\n{summary}\n\n"
                f"### 🔍 Root Causes\n{causes_md}\n\n"
                f"### 🛠️ Suggested Fixes\n{fixes_md}\n\n"
                f"### 🏷️ Key Terms / Error Codes\n{kw_md}"
            )
            return result

        except json.JSONDecodeError as exc:
            return (
                f"⚠️ The model returned invalid JSON.\n\nRaw response:\n{raw}\n\n"
                f"Parse error: {exc}"
            )
        except Exception as exc:
            return f"❌ Log analysis failed: {exc}"

    async def _arun(self, logs: str) -> str:
        return self._run(logs)

"""
terraform_tool.py
-----------------
LangChain Tool for generating Terraform Infrastructure-as-Code.

Given a plain-English description of the desired infrastructure, the tool
calls the Bedrock LLM to produce three Terraform files:
  • main.tf       – provider + resource definitions
  • variables.tf  – input variable declarations
  • outputs.tf    – output value declarations

The generated files are saved under  generated/<sanitised_name>/
so each generation run gets its own directory.
"""

import os
import re
import json
import textwrap
from pathlib import Path
from datetime import datetime

from langchain.tools import BaseTool
from langchain_aws import ChatBedrock
from langchain.schema import HumanMessage, SystemMessage
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

GENERATED_DIR = Path("generated")

SYSTEM_PROMPT = textwrap.dedent("""\
    You are an expert Terraform engineer.
    When given an infrastructure description you MUST respond with a single
    JSON object (no markdown fences, pure JSON) with exactly these keys:
      "main_tf"       – complete content of main.tf
      "variables_tf"  – complete content of variables.tf
      "outputs_tf"    – complete content of outputs.tf
      "summary"       – 2-3 sentence human-readable description of what was generated

    Follow Terraform best practices:
    - Pin provider versions
    - Use variables for every hard-coded value
    - Add helpful inline comments
    - Use locals{} where it aids readability
""")


def _sanitise(name: str) -> str:
    """Convert a free-form string to a safe directory name."""
    name = re.sub(r"[^\w\s-]", "", name.lower())
    name = re.sub(r"[\s_]+", "-", name).strip("-")
    return name[:60] or "infra"


def _save_files(directory: Path, main: str, variables: str, outputs: str) -> list[str]:
    """Persist the three Terraform files and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, content in [
        ("main.tf", main),
        ("variables.tf", variables),
        ("outputs.tf", outputs),
    ]:
        file_path = directory / filename
        file_path.write_text(content, encoding="utf-8")
        paths.append(str(file_path))
    return paths


# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------

class TerraformInput(BaseModel):
    description: str = Field(
        ...,
        description="Plain-English description of the AWS infrastructure to generate."
    )


# ---------------------------------------------------------------------------
# LangChain Tool
# ---------------------------------------------------------------------------

class TerraformGeneratorTool(BaseTool):
    """Generates Terraform code from a natural-language infrastructure description."""

    name: str = "terraform_generator"
    description: str = (
        "Use this tool when the user wants to generate Terraform / IaC code. "
        "Input: a plain-English description of the required AWS infrastructure. "
        "Output: generated main.tf, variables.tf, and outputs.tf saved to disk, "
        "plus a human-readable summary."
    )
    args_schema: type[BaseModel] = TerraformInput

    # The LLM is injected at construction time so we keep the tool stateless
    llm: ChatBedrock = Field(default=None, exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, description: str) -> str:
        """Synchronous entry-point called by the LangChain agent."""
        try:
            # 1. Ask the LLM for structured Terraform code
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Generate Terraform code for: {description}"),
            ]
            response = self.llm.invoke(messages)
            raw = response.content.strip()

            # 2. Parse the JSON response
            # Strip optional markdown code fences that the model may add
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw)
            data = json.loads(raw)

            main_tf      = data.get("main_tf", "# (empty)")
            variables_tf = data.get("variables_tf", "# (empty)")
            outputs_tf   = data.get("outputs_tf", "# (empty)")
            summary      = data.get("summary", "Terraform files generated.")

            # 3. Persist files
            folder_name = _sanitise(description)
            timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir     = GENERATED_DIR / f"{folder_name}_{timestamp}"
            saved_paths = _save_files(out_dir, main_tf, variables_tf, outputs_tf)

            # 4. Return a human-friendly report
            result = (
                f"✅ **Terraform code generated successfully!**\n\n"
                f"📁 **Output directory:** `{out_dir}`\n\n"
                f"📄 **Files created:**\n"
                + "\n".join(f"  • `{p}`" for p in saved_paths)
                + f"\n\n📝 **Summary:** {summary}\n\n"
                f"---\n\n"
                f"**main.tf**\n```hcl\n{main_tf}\n```\n\n"
                f"**variables.tf**\n```hcl\n{variables_tf}\n```\n\n"
                f"**outputs.tf**\n```hcl\n{outputs_tf}\n```"
            )
            return result

        except json.JSONDecodeError as exc:
            return (
                f"⚠️ The model returned invalid JSON. Raw response:\n\n{raw}\n\n"
                f"Parse error: {exc}"
            )
        except Exception as exc:
            return f"❌ Terraform generation failed: {exc}"

    async def _arun(self, description: str) -> str:
        """Async entry-point – delegates to the sync version."""
        return self._run(description)

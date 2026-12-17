"""scaffold tool — create a new project from a starter template."""

from typing import Literal

from langchain_core.tools import tool

from agent.templates import get_template, list_templates
from agent.workspace import safe_path


@tool
def scaffold(
    action: Literal["list", "apply"] = "list",
    template: str = "",
    dest: str = "",
) -> str:
    """
    List starter templates, or create a new project from one.

    Use when starting a NEW website/app and a proven starter structure fits
    (landing page, small Flask app, Python CLI): it writes all boilerplate
    files deterministically in one call — then customise them with file_io.
    Do NOT use to edit existing files' contents (that is `file_io`), and
    apply() refuses to overwrite anything already on disk.

    Args:
        action: "list" to see templates, "apply" to create a project
        template: Template name (see list)
        dest: Folder inside the workspace to create (default: <template>)
    """
    try:
        if action == "list":
            lines = [f"- {name}: {desc}" for name, desc in list_templates()]
            return "Available templates (use action='apply'):\n" + "\n".join(lines)

        tpl = get_template(template)
        if tpl is None:
            names = ", ".join(n for n, _ in list_templates())
            return f"Unknown template '{template}'. Available: {names}"
        dest = (dest or template).strip().rstrip("/\\")
        base = safe_path(dest)
        if base.exists() and any(base.iterdir()):
            return f"Error: destination '{dest}' already exists and is not empty; refusing to overwrite."
        created = []
        for rel, content in tpl["files"].items():
            target = safe_path(f"{dest}/{rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            created.append(f"{dest}/{rel}")
        return f"Scaffolded '{template}' into '{dest}':\n" + "\n".join(f"- {c}" for c in created)
    except Exception as e:
        return f"scaffold error: {type(e).__name__}: {e}"

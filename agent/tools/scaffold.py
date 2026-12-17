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
    Do NOT use to edit existing files' contents (that is `file_io`).
    apply() never overwrites: it creates missing files, skips identical
    ones, and refuses only when a file with different content collides.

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
        # Collision = same relative file exists with DIFFERENT content.
        # (A dest containing only .git/empty dirs — e.g. after `git init` —
        # must not block scaffolding; measured live failure.)
        collisions, skipped = [], []
        plan_files = []
        for rel, content in tpl["files"].items():
            target = safe_path(f"{dest}/{rel}")
            plan_files.append((rel, content, target))
            if target.exists():
                if target.read_text(encoding="utf-8", errors="replace") == content:
                    skipped.append(f"{dest}/{rel}")
                else:
                    collisions.append(f"{dest}/{rel}")
        if collisions:
            return (
                "Error: refusing to overwrite existing files with different content: "
                + ", ".join(collisions)
            )
        created = []
        for rel, content, target in plan_files:
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            created.append(f"{dest}/{rel}")
        lines = [f"- created {c}" for c in created] + [f"- identical, skipped {c}" for c in skipped]
        return f"Scaffolded '{template}' into '{dest}':\n" + ("\n".join(lines) or "- (nothing to do)")
    except Exception as e:
        return f"scaffold error: {type(e).__name__}: {e}"

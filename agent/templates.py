"""Starter templates for building websites/apps with ease.

Why templates exist (measured reason): asking an LLM to hand-write every
boilerplate file for a new project costs several tool rounds and the files
drift (missing CSS link, unclosed tags). A deterministic scaffold writes a
known-good structure in one call; the agent then customises content with
file_io and verifies with shell. Templates are plain data — easy to audit.
"""

from __future__ import annotations

TEMPLATES: dict[str, dict] = {
    "landing": {
        "description": "Static landing page: index.html + styles.css + script.js",
        "files": {
            "index.html": """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>My Landing Page</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <header><h1>My Landing Page</h1></header>
  <main>
    <section class="hero">
      <h2>Welcome</h2>
      <p>Describe your product or service here.</p>
      <a class="cta" href="#contact">Get started</a>
    </section>
    <section id="features">
      <h3>Features</h3>
      <ul>
        <li>Fast</li>
        <li>Reliable</li>
        <li>Easy to use</li>
      </ul>
    </section>
    <section id="contact">
      <h3>Contact</h3>
      <p>hello@example.com</p>
    </section>
  </main>
  <script src="script.js"></script>
</body>
</html>
""",
            "styles.css": """body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 880px; padding: 0 1rem; line-height: 1.5; }
.hero { text-align: center; padding: 3rem 1rem; }
.cta { display: inline-block; padding: .6rem 1.2rem; background: #2563eb; color: #fff; border-radius: .5rem; text-decoration: none; }
""",
            "script.js": """// Landing page behaviour. Add interactivity here.
console.log("landing ready");
""",
            "README.md": """# Landing page

Static site — no build step.

## Run
Open `index.html` in a browser, or serve it:

    python -m http.server 8000

Then visit http://localhost:8000
""",
        },
    },
    "flask_app": {
        "description": "Minimal Flask web app: app.py + template + requirements",
        "files": {
            "app.py": '''"""Minimal Flask app."""
from flask import Flask, render_template

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html", title="My App")


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
''',
            "requirements.txt": "flask>=3.0\n",
            "templates/index.html": """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>{{ title }}</title></head>
<body><h1>{{ title }}</h1><p>It works.</p></body>
</html>
""",
            "README.md": """# Flask app

## Run

    pip install -r requirements.txt
    python app.py

Then visit http://127.0.0.1:5000 (health check: /health)
""",
        },
    },
    "python_cli": {
        "description": "Small Python CLI tool: main.py + smoke test + README",
        "files": {
            "main.py": '''"""Small CLI tool."""
import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="My CLI tool")
    parser.add_argument("name", nargs="?", default="world", help="Who to greet")
    args = parser.parse_args()
    print(f"Hello, {args.name}!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
''',
            "test_main.py": """import subprocess
import sys
from pathlib import Path


def test_greet():
    out = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("main.py")), "CI"],
        capture_output=True, text=True, check=True,
    )
    assert "Hello, CI!" in out.stdout
""",
            "README.md": """# Python CLI

## Run

    python main.py [name]

## Test

    python -m pytest -q
""",
        },
    },
}


def list_templates() -> list[tuple[str, str]]:
    return [(name, t["description"]) for name, t in sorted(TEMPLATES.items())]


def get_template(name: str) -> dict | None:
    return TEMPLATES.get((name or "").strip().lower())

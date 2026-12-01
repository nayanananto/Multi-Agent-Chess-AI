"""Print the project report to PDF using a local Chromium-based browser."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def find_browser(explicit=None):
    candidates = [
        explicit,
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise SystemExit("Install Chrome or Edge, or supply --browser with its executable path.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    args = parser.parse_args()
    browser = find_browser(args.browser)
    source = ROOT / "reports/MultiAgentChessAI_Methodology_and_Results.html"
    output = source.with_suffix(".pdf")
    if not source.exists():
        raise SystemExit("Run scripts/build_final_project_report.py first.")
    html = source.read_text(encoding="utf-8")
    html = html.replace("<details>", '<section class="appendix">')
    html = html.replace("<details open>", '<section class="appendix">')
    html = html.replace("</details>", "</section>")
    html = html.replace("<summary>", "<h3>").replace("</summary>", "</h3>")
    html = html.replace("</style>", """
@media print {
  @page {
    margin: 16mm;
    @bottom-center {
      content: counter(page);
      font: 9pt Arial, sans-serif;
      color: #53656c;
    }
  }
  .appendix { break-before: page; }
}
</style>""")
    with tempfile.TemporaryDirectory(prefix="chess-report-") as temporary:
        folder = Path(temporary)
        printable = folder / "report.html"
        printable.write_text(html, encoding="utf-8")
        process = subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                "--no-pdf-header-footer",
                "--export-tagged-pdf",
                f"--user-data-dir={folder / 'profile'}",
                f"--print-to-pdf={output}",
                printable.as_uri(),
            ],
            capture_output=True,
            timeout=90,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if process.returncode or not output.is_file() or output.stat().st_size < 1000:
            raise SystemExit("Browser PDF export failed. Check the browser installation.")
    print(output)


if __name__ == "__main__":
    main()

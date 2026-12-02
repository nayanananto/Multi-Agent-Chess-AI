"""Rebuild the recorded demo and export a standalone, offline-capable ZIP."""

from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chess_ai.demo_data import WEB_ROOT, write_demo_data


def main():
    write_demo_data()
    assets = (
        "index.html",
        "styles.css",
        "app.js",
        "demo-data.js",
        "pieces.js",
        "play.html",
        "play.js",
    )
    missing = [name for name in assets if not (WEB_ROOT / name).is_file()]
    if missing:
        raise SystemExit("Missing demo assets: " + ", ".join(missing))
    target = ROOT / "outputs/Multi-Agent-Chess-AI-Interactive-Demo.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for name in assets:
            archive.write(WEB_ROOT / name, name)
        archive.writestr(
            "README.txt",
            "Multi-Agent Chess AI - Interactive Demo\n\n"
            "Extract every file into one folder, then open index.html.\n"
            "Recorded replay includes all 20 real GPT-4o mini experiment cases.\n"
            "No Python, internet, API key, or API spend is needed for replay.\n"
            "Animation presents workflow stages; it does not measure model timing.\n\n"
            "For a public static site, upload these four assets together.\n"
            "For live analysis, use the Python backend from the full project:\n"
            "python -m chess_ai.demo --live\n"
            "Keep OPENAI_API_KEY in a local .env file. Live API mode is localhost only.\n\n"
            "Code: https://github.com/nayanananto/Multi-Agent-Chess-AI\n",
        )
    print(target)


if __name__ == "__main__":
    main()

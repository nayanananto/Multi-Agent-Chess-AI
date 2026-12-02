"""Export committed/tracked project files without credentials or local outputs."""
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    target = ROOT / "outputs/Multi-Agent-Chess-AI-Gameplay.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for name in paths:
            if not name:
                continue
            relative = Path(name)
            if relative.name.startswith(".env") and relative.name != ".env.example":
                raise ValueError("A credential file must never be included in the project bundle.")
            source = ROOT / relative
            if source.is_file():
                archive.write(source, "Multi-Agent-Chess-AI/" + relative.as_posix())
    print(target)


if __name__ == "__main__":
    main()

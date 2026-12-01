from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

LAB_DIR = Path(__file__).resolve().parent
REPORT_DIR = LAB_DIR / "report"
SUBMISSION = LAB_DIR / "submission" / "cw4_275462_275486.zip"


def create_archive(destination: Path, sources: tuple[Path, ...]) -> None:
    warsaw = datetime.now(ZoneInfo("Europe/Warsaw"))
    timestamp = (*warsaw.timetuple()[:5], warsaw.second // 2 * 2)
    files = {path.name: path.read_bytes() for path in sources}
    destination.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        draft = Path(temp) / destination.name
        with zipfile.ZipFile(draft, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in files.items():
                entry = zipfile.ZipInfo(name, timestamp)
                archive.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(draft) as archive:
            if archive.testzip() is not None or archive.namelist() != list(files):
                raise RuntimeError("The submission archive has invalid contents.")
            for entry in archive.infolist():
                if entry.date_time != timestamp or archive.read(entry) != files[entry.filename]:
                    raise RuntimeError(
                        f"The archived {entry.filename} differs from the final file."
                    )
        draft.replace(destination)


def main() -> None:
    if shutil.which("latexmk") is None:
        raise SystemExit("Install latexmk and TeX Live to compile the report locally.")

    analysis = LAB_DIR / "zadanie1.py"
    subprocess.run([sys.executable, str(analysis)], check=True)
    pdf = LAB_DIR / "outputs" / "sprawozdanie.pdf"
    pdf.parent.mkdir(exist_ok=True)
    with TemporaryDirectory() as temp:
        subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-outdir={temp}",
                "main.tex",
            ],
            cwd=REPORT_DIR,
            check=True,
        )
        shutil.copyfile(Path(temp) / "main.pdf", pdf)

    create_archive(SUBMISSION, (analysis, pdf))
    print(f"Report: {pdf}")
    print(f"Submission: {SUBMISSION} ({SUBMISSION.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

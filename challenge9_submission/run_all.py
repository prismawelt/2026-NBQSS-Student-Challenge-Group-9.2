"""Run the required challenge and the supplied advanced extensions end to end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SUBMISSION_DIRECTORY = Path(__file__).resolve().parent
WORKSPACE_ROOT = SUBMISSION_DIRECTORY.parent
REQUIRED_SCRIPT = SUBMISSION_DIRECTORY / "challenge9_required.py"
ADVANCED_SCRIPT = SUBMISSION_DIRECTORY / "challenge9_advanced_complete.py"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-length", type=int, default=13)
    parser.add_argument(
        "--skip-advanced",
        action="store_true",
        help="run only the PDF-required exhaustive part",
    )
    return parser.parse_args()


def run_checked(command: list[str], working_directory: Path) -> None:
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=working_directory, check=True)


def main() -> None:
    arguments = parse_arguments()
    run_checked(
        [
            sys.executable,
            str(REQUIRED_SCRIPT),
            "--max-length",
            str(arguments.max_length),
            "--output-dir",
            str(SUBMISSION_DIRECTORY / "required_output"),
        ],
        WORKSPACE_ROOT,
    )

    if not arguments.skip_advanced:
        if not ADVANCED_SCRIPT.exists():
            raise FileNotFoundError(f"advanced implementation not found: {ADVANCED_SCRIPT}")
        run_checked([sys.executable, str(ADVANCED_SCRIPT)], SUBMISSION_DIRECTORY)

        run_checked(
            [sys.executable, str(SUBMISSION_DIRECTORY / "validate_submission.py")],
            WORKSPACE_ROOT,
        )

    run_checked(
        [
            sys.executable,
            "-m",
            "unittest",
            "challenge9_submission.test_challenge9_required",
        ],
        WORKSPACE_ROOT,
    )


if __name__ == "__main__":
    main()

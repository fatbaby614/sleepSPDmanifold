"""Run the SHHS envelope controls and Sleep Cassette replication on Windows or Linux."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shhs", type=Path, required=True)
    parser.add_argument("--sleep-edf", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    scripts = Path(__file__).resolve().parent
    for script, root in [("n2_envelope_controls.py", args.shhs),
                         ("n2_sleepedf_replication.py", args.sleep_edf)]:
        subprocess.run([sys.executable, str(scripts / script), str(root),
                        "--workers", str(args.workers)], check=True)


if __name__ == "__main__":
    main()

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CSV_DIR = ROOT / "csv"
RESULTS_DIR = ROOT / "results"
USER_IDS = ("U001", "U002", "U003", "U004", "U005")


def run_stage(script_path, environment=None):
    subprocess.run(
        [sys.executable, str(ROOT / script_path)],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def prepare_data(refresh=False):
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    synthetic_file = CSV_DIR / "synthetic_trading_history.csv"
    processed_file = CSV_DIR / "processed_trading_history.csv"
    features_file = CSV_DIR / "user_level_features.csv"

    regenerate = refresh or not synthetic_file.exists()
    if synthetic_file.exists() and not refresh:
        with synthetic_file.open(
            newline="",
            encoding="utf-8-sig"
        ) as data_file:
            reader = csv.DictReader(data_file)
            if "user_id" not in (reader.fieldnames or []):
                raise ValueError(
                    "Synthetic trade data is missing the user_id column."
                )
            existing_user_ids = {
                row["user_id"] for row in reader if row["user_id"]
            }
        regenerate = existing_user_ids != set(USER_IDS)

    if regenerate:
        run_stage(Path("simulation") / "generate_data.py")

    if regenerate or not processed_file.exists():
        run_stage(Path("modules") / "feature_engineering.py")

    if regenerate or not features_file.exists():
        run_stage(Path("modules") / "user_features.py")

    for user_id in USER_IDS:
        user_analysis = RESULTS_DIR / f"ensemble_analysis_{user_id}"
        if regenerate or not (
            (user_analysis / "anomaly_events.csv").exists()
            and (user_analysis / "user_behaviour_classification.csv").exists()
        ):
            environment = os.environ.copy()
            environment["TRADING_USER_ID"] = user_id
            run_stage(
                Path("modules") / "anomaly_detection.py",
                environment=environment
            )


def main():
    parser = argparse.ArgumentParser(
        description="Launch the trading behaviour dashboard."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Regenerate data and rerun all analyses.",
    )
    args = parser.parse_args()

    os.chdir(ROOT)
    prepare_data(refresh=args.refresh)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "modules" / "dashboard.py"),
        ],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()

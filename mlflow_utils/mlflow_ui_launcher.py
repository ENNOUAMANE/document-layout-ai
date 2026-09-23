#!/usr/bin/env python3
"""
MLflow UI Launcher

Launches MLflow UI using the MLflow database stored
in the project root.

Project structure:

    document-layout-ai/
    ├── mlflow.db
    ├── mlflow_utils/
    │   └── mlflow_ui_launcher.py
    └── ...

Usage:
    python mlflow_utils/mlflow_ui_launcher.py

    Custom port:
    python mlflow_utils/mlflow_ui_launcher.py --port 5001

    Custom database:
    python mlflow_utils/mlflow_ui_launcher.py --db-path "C:/path/to/mlflow.db"
"""

import argparse
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path


def launch_mlflow_ui(
    db_path: str,
    port: int = 5000,
    host: str = "127.0.0.1",
):
    """
    Launch MLflow UI.

    Args:
        db_path: Path to MLflow SQLite database.
        port: Port number.
        host: Host address.
    """

    print("\n" + "=" * 70)
    print("MLflow UI Launcher")
    print("=" * 70)

    # ---------------------------------------------------------
    # Normalize database path
    # ---------------------------------------------------------
    db_path = Path(db_path).resolve()

    # ---------------------------------------------------------
    # Check database exists
    # ---------------------------------------------------------
    if not db_path.is_file():
        print(f"❌ Database not found: {db_path}")
        print("\nExpected location:")
        print(f"   {db_path}")
        sys.exit(1)

    print(f"✓ Database: {db_path}")
    print(f"✓ Host: {host}")
    print(f"✓ Port: {port}")

    # ---------------------------------------------------------
    # Build SQLite tracking URI
    # ---------------------------------------------------------
    db_path_uri = db_path.as_posix()
    tracking_uri = f"sqlite:///{db_path_uri}"

    print(f"✓ Tracking URI: {tracking_uri}")

    # ---------------------------------------------------------
    # Browser URL
    # ---------------------------------------------------------
    browser_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{browser_host}:{port}"

    # ---------------------------------------------------------
    # Open browser after MLflow starts
    # ---------------------------------------------------------
    def open_browser():
        time.sleep(3)

        print(f"\n📖 Opening {url} in your browser...")

        try:
            webbrowser.open(url)
        except Exception as e:
            print(f"⚠️ Could not open browser automatically: {e}")
            print(f"   Open manually: {url}")

    browser_thread = threading.Thread(
        target=open_browser,
        daemon=True,
    )

    browser_thread.start()

    # ---------------------------------------------------------
    # Launch MLflow
    # ---------------------------------------------------------
    print("\n🚀 Starting MLflow server...")
    print("(Press Ctrl+C to stop)\n")

    try:
        cmd = [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            tracking_uri,
            "--host",
            host,
            "--port",
            str(port),
        ]

        subprocess.run(cmd, check=True)

    except KeyboardInterrupt:
        print("\n\n✓ MLflow UI stopped.")
        sys.exit(0)

    except FileNotFoundError:
        print("❌ Python/MLflow command not found!")

        print("\nMake sure MLflow is installed in your environment:")
        print("  pip install mlflow")

        sys.exit(1)

    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error launching MLflow: {e}")
        sys.exit(1)


def main():
    """Main entry point."""

    parser = argparse.ArgumentParser(
        description="Launch MLflow UI"
    )

    # ---------------------------------------------------------
    # Project root
    #
    # __file__ is:
    # document-layout-ai/mlflow_utils/mlflow_ui_launcher.py
    #
    # parent        -> mlflow_utils
    # parent.parent -> document-layout-ai
    # ---------------------------------------------------------
    project_root = Path(__file__).resolve().parent.parent

    # Database is stored directly in the project root
    default_db_path = project_root / "mlflow_experiments.db"

    #default_db_path = Path("/content/document-layout-ai/test_mlflow.db")

    parser.add_argument(
        "--db-path",
        type=str,
        default=str(default_db_path),
        help=(
            f"Path to MLflow SQLite database "
            f"(default: {default_db_path})"
        ),
    )

    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port number (default: 5000)",
    )

    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address (default: 127.0.0.1)",
    )

    args = parser.parse_args()

    launch_mlflow_ui(
        db_path=args.db_path,
        port=args.port,
        host=args.host,
    )


if __name__ == "__main__":
    main()
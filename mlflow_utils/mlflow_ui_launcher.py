#!/usr/bin/env python3
"""
MLflow UI Launcher

Launches MLflow UI via command line (works with all MLflow versions).

Usage:
    python launch_mlflow_fixed.py
    python launch_mlflow_fixed.py --port 5001
"""

import subprocess
import sys
import time
import webbrowser
import argparse
from pathlib import Path


def launch_mlflow_ui(db_path: str, port: int = 5000, host: str = "127.0.0.1"):
    """
    Launch MLflow UI using command line.
    
    Args:
        db_path: Path to MLflow database
        port: Port number (default: 5000)
        host: Host address (default: 127.0.0.1)
    """
    
    print("\n" + "=" * 70)
    print("MLflow UI Launcher")
    print("=" * 70)
    print(f"✓ Database: {db_path}")
    print(f"✓ Host: {host}")
    print(f"✓ Port: {port}")
    
    # Build the tracking URI
    tracking_uri = f"sqlite:///{db_path}"
    print(f"✓ Tracking URI: {tracking_uri}")
    
    # Open browser after a delay
    def open_browser():
        time.sleep(2)
        url = f"http://{host}:{port}"
        print(f"\n📖 Opening {url} in your browser...")
        try:
            webbrowser.open(url)
        except Exception as e:
            print(f"⚠️  Could not open browser: {e}")
            print(f"   Manually navigate to: {url}")
    
    import threading
    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()
    
    # Launch MLflow UI via command line
    print("\n🚀 Starting MLflow server...")
    print("(Press Ctrl+C to stop)\n")
    
    try:
        # Use subprocess to run mlflow ui command
        cmd = [
            "mlflow", "ui",
            "--backend-store-uri", tracking_uri,
            "--host", host,
            "--port", str(port)
        ]
        
        subprocess.run(cmd, check=True)
    
    except KeyboardInterrupt:
        print("\n\n✓ MLflow UI stopped.")
        sys.exit(0)
    except FileNotFoundError:
        print("❌ MLflow command not found!")
        print("\nMake sure MLflow is installed:")
        print("  pip install mlflow")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error launching MLflow: {e}")
        sys.exit(1)


def main():
    """Main entry point."""
    
    parser = argparse.ArgumentParser(
        description="Launch MLflow UI"
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="/root/mlflow_data/mlflow.db",
        help="Path to MLflow database (default: /root/mlflow_data/mlflow.db)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port number (default: 5000)"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address (default: 127.0.0.1)"
    )
    
    args = parser.parse_args()
    
    # Convert Windows path to work with MLflow
    db_path = args.db_path.replace("\\", "/")
    
    launch_mlflow_ui(db_path, port=args.port, host=args.host)


if __name__ == "__main__":
    main()
"""
Check that a built GetDist GUI application starts.

Runs the app with --check_start, which writes a file from the GUI event loop once the window is shown, then exits.
An app that crashes, hangs or stops at an error message fails. It does not change any saved GUI settings.

Usage:
    python scripts/test_gui_app.py "dist/GetDist GUI.app"
    python scripts/test_gui_app.py dist/GetDistGUI
"""

import argparse
import glob
import os
import subprocess
import sys
import tempfile


def find_executable(path):
    """Get the executable in an app bundle (Mac) or PyInstaller output directory (Windows)"""
    for name in [os.path.join("Contents", "MacOS", "GetDistGUI"), "GetDistGUI.exe", "GetDistGUI"]:
        executable = os.path.join(path, name)
        if os.path.isfile(executable):
            return executable
    sys.exit(f"Error: no GetDistGUI executable found in {path}")


def check_app(executable, timeout):
    print(f"Checking {executable}")
    with tempfile.TemporaryDirectory() as temp_dir:
        check_file = os.path.join(temp_dir, "started")
        process = subprocess.Popen(
            [executable, "--check_start", check_file], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        try:
            print(process.communicate(timeout=timeout)[0])
        except subprocess.TimeoutExpired:
            process.kill()
            print(process.communicate()[0])
            sys.exit(f"Error: the app did not start in {timeout:g} seconds (it may be showing an error message)")
        if process.returncode:
            sys.exit(f"Error: the app failed with exit code {process.returncode}")
        if not os.path.exists(check_file):
            sys.exit("Error: the app closed before its window was running")
        with open(check_file, encoding="utf-8") as f:
            print(f"GetDist GUI {f.read()} started successfully")


def main():
    parser = argparse.ArgumentParser(description="Check that a built GetDist GUI application starts")
    parser.add_argument("path", help="App bundle or PyInstaller output directory (wildcards allowed)")
    parser.add_argument("--timeout", type=float, default=180, help="Seconds allowed for the app to start")
    args = parser.parse_args()
    paths = glob.glob(args.path)
    if len(paths) != 1:
        sys.exit(f"Error: expected one app matching {args.path}, found {paths}")
    check_app(find_executable(paths[0]), args.timeout)


if __name__ == "__main__":
    main()

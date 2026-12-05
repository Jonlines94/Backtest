"""Entry point used to build btlab.exe (PyInstaller, windowed).

No arguments  -> desktop app.
With arguments (e.g. `btlab.exe auto --once` from Task Scheduler) -> command line. Output goes to the
console it was started from, if any, otherwise to logs/console.log.
"""
import multiprocessing
import os
import sys


def _attach_output():
    if not getattr(sys, "frozen", False) or len(sys.argv) < 2:
        return
    if sys.stdout is not None:
        return
    if os.name == "nt":
        import ctypes
        if ctypes.windll.kernel32.AttachConsole(-1):  # started from cmd/PowerShell: print there
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1)
            sys.stderr = sys.stdout
            return
    from btlab import paths
    paths.ensure()
    sys.stdout = open(paths.LOGS / "console.log", "a", encoding="utf-8", errors="replace", buffering=1)
    sys.stderr = sys.stdout


if __name__ == "__main__":
    multiprocessing.freeze_support()  # must come first: worker processes of the parallel optimiser
    _attach_output()
    from btlab.cli import main
    main()

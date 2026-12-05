"""Entry point used to build btlab.exe (PyInstaller)."""
import multiprocessing

from btlab.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()  # needed for parallel optimisation inside a frozen EXE
    main()

import multiprocessing

from btlab.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()  # required for parallel optimisation inside the EXE
    main()

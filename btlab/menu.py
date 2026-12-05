"""Interactive menu shown when btlab.exe is double-clicked."""
from __future__ import annotations

import os
import shlex
import traceback

from . import journal, paths, runner, updater
from .version import __version__

BANNER = r"""
  ===========================================================
   btlab {version}  -  backtesting lab for stocks, forex & crypto
   Data: Binance | MT5 | Yahoo | TradingView CSV
  ===========================================================
"""

MENU = """
  1  Update ALL market data (downloads full history first time, then only new bars)
  2  Run full test: update data + walk-forward every strategy on every market + log it
  3  AUTO MODE: repeat option 2 every N hours (keeps growing the history and the log)
  4  Schedule with Windows so it runs daily even when btlab is closed
  5  Backtest one market/strategy (custom command)
  6  Open the running log dashboard (history.html)
  7  Open folder (reports, logs, data)
  8  Edit markets & settings (btlab_config.yaml)
  9  List strategies
  U  Check for updates / install update
  0  Exit
"""


def _pause():
    input("\n  Press Enter to return to the menu...")


def _ask(prompt, default=""):
    v = input(f"  {prompt} [{default}]: ").strip()
    return v or default


def menu():
    paths.ensure()
    conf = runner.load_config()  # creates the default settings file on first run
    journal.log().info(f"menu started, version {__version__}")
    pending = None
    if updater.settings(conf)["check_on_start"]:
        print("  Checking for updates...")
        pending = updater.check(conf)
    while True:
        os.system("cls" if os.name == "nt" else "clear")
        print(BANNER.format(version=__version__))
        if pending:
            print(f"  *** UPDATE AVAILABLE: version {pending['version']} - press U to install ***\n")
        print(f"  Home folder: {paths.APP}")
        if journal.RESULTS.exists():
            import pandas as pd
            r = pd.read_csv(journal.RESULTS, usecols=["run_time"])
            print(f"  Log: {r['run_time'].nunique()} runs recorded, last {r['run_time'].max()} UTC")
        print(MENU)
        choice = input("  Choose: ").strip()
        try:
            if choice == "1":
                runner.update_data(runner.load_config())
                _pause()
            elif choice == "2":
                runner.scan(runner.load_config())
                _pause()
            elif choice == "3":
                conf = runner.load_config()
                h = float(_ask("Run every how many hours?", str((conf.get("auto") or {}).get("every_hours", 24))))
                runner.auto(every_hours=h)
            elif choice == "4":
                at = _ask("Start time HH:MM", "07:00")
                every = int(_ask("Repeat every N hours (0 = once a day)", "0"))
                runner.schedule(at, every)
                _pause()
            elif choice == "5":
                from .cli import main
                print("\n  Examples:")
                print("    backtest --source binance --symbol BTCUSDT -t 4h -s donchian_breakout --mc")
                print("    walkforward --source yahoo --symbol SPY -t 1d -s rsi_reversion --long-only")
                print("    optimize --source mt5 --symbol XAUUSD -t 1h -s supertrend --utc-offset 2")
                print("    backtest --source csv --symbol \"C:/exports/BINANCE_ETHUSDT, 60.csv\" -t 4h -s ema_cross")
                cmd = input("\n  btlab> ").strip()
                if cmd:
                    main(shlex.split(cmd, posix=os.name != "nt"))
                _pause()
            elif choice == "6":
                p = journal.build_history_report()
                if p:
                    runner.open_path(p)
                else:
                    print("  No runs logged yet - choose option 2 first.")
                    _pause()
            elif choice == "7":
                runner.open_path(paths.APP)
            elif choice == "8":
                if os.name == "nt":
                    os.system(f'notepad "{paths.CONFIG}"')
                else:
                    print(f"  Edit {paths.CONFIG}")
                    _pause()
            elif choice == "9":
                from .cli import main
                main(["strategies"])
                _pause()
            elif choice.lower() == "u":
                rel = pending or updater.check(runner.load_config())
                if not rel:
                    print(f"  You have the latest version ({__version__}).")
                    _pause()
                    continue
                print(f"\n  New version {rel['version']}:\n")
                print("  " + (rel["notes"][:1500] or "(no release notes)").replace("\n", "\n  "))
                if _ask("\n  Install now? Your data, logs and settings are kept. (y/n)", "y").lower().startswith("y"):
                    if not updater.install(rel, runner.load_config()):
                        _pause()
            elif choice == "0":
                return
        except KeyboardInterrupt:
            print("\n  Stopped.")
            _pause()
        except SystemExit:
            _pause()
        except Exception as e:
            journal.log().exception(f"menu option {choice} failed")
            traceback.print_exc()
            print(f"\n  Error: {e}  (details in logs/btlab.log)")
            _pause()

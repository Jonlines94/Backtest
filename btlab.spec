# PyInstaller build recipe:  pyinstaller btlab.spec   ->  dist/btlab.exe (single file)
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas, binaries, hiddenimports = [], [], []
for pkg in ("plotly", "yfinance", "curl_cffi", "pyarrow", "pyqtgraph"):
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hiddenimports += h
    except Exception:
        pass  # optional package not installed
hiddenimports += collect_submodules("btlab") + ["MetaTrader5", "yaml", "requests"]

datas += [("assets/btlab.ico", "assets")]
a = Analysis(["btlab_app.py"], pathex=["."], binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             excludes=["tkinter", "matplotlib", "IPython", "notebook", "pytest", "PySide6.QtWebEngineCore",
                       "PySide6.Qt3DCore", "PySide6.QtQml", "PySide6.QtQuick"], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name="btlab", console=False, upx=False,
          icon="assets/btlab.ico")  # windowed app: no black console window

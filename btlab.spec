# PyInstaller build recipe:  pyinstaller btlab.spec   ->  dist/btlab.exe (single file)
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas, binaries, hiddenimports = [], [], []
for pkg in ("plotly", "yfinance", "curl_cffi", "pyarrow"):
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hiddenimports += h
    except Exception:
        pass  # optional package not installed
hiddenimports += collect_submodules("btlab") + ["MetaTrader5", "yaml", "requests"]

a = Analysis(["btlab_app.py"], pathex=["."], binaries=binaries, datas=datas, hiddenimports=hiddenimports,
             excludes=["tkinter", "matplotlib", "IPython", "notebook", "pytest"], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name="btlab", console=True, upx=False,
          icon=None)

"""``decoyfs-gui``: start the browser interface on this computer."""
from __future__ import annotations

import argparse
import os
import sys

# Teal accent with light and dark palettes; the user switches in the app menu (Settings > Theme).
_THEMES = {
    "light": dict(primaryColor="#0d9488", backgroundColor="#f6f8fb", secondaryBackgroundColor="#ffffff", textColor="#16202e",
                  borderColor="#d5dde8", baseRadius="large"),
    "dark": dict(primaryColor="#2dd4bf", backgroundColor="#0b1220", secondaryBackgroundColor="#141d30", textColor="#e6edf7",
                 borderColor="#27344d", baseRadius="large"),
}
THEME_FLAGS = [f for mode, opts in _THEMES.items() for k, v in opts.items() for f in (f"--theme.{mode}.{k}", v)]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="decoyfs-gui", description="DecoyFS graphical interface (runs locally; data never leaves this computer).")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    a = ap.parse_args(argv)
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        sys.exit('The interface needs Streamlit. Install it with:  pip install "decoyfs[gui]"')
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui.py")
    sys.argv = ["streamlit", "run", script, "--server.port", str(a.port), "--server.address", "127.0.0.1",
                "--browser.gatherUsageStats", "false", "--server.headless", str(a.no_browser).lower(),
                "--server.maxUploadSize", "500"] + THEME_FLAGS
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()

"""The dashboard must still find the ``app`` package when dashboard/ shadows it.

``streamlit run dashboard/app.py`` prepends dashboard/ to sys.path at startup
(streamlit.web.bootstrap._fix_sys_path) while the cwd is already on sys.path, so
``dashboard/app.py`` is the first ``app`` that ``import app.services...`` finds.
The script therefore has to put the project root ahead of its own folder.
"""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = ROOT / "dashboard"
SCRIPT = DASHBOARD / "app.py"


def test_dashboard_imports_shared_services_when_its_folder_shadows_app():
    original = list(sys.path)
    # Mirror the layout streamlit run creates: repo root on the path, and the
    # script's own folder at the front of it. The real server never imports the
    # repository's ``app`` package first, so drop it from the module cache too.
    cached = {
        name: module
        for name, module in sys.modules.items()
        if name == "app" or name.startswith("app.")
    }
    for name in cached:
        del sys.modules[name]
    sys.path.append(str(ROOT))
    sys.path.insert(0, str(DASHBOARD))
    try:
        at = AppTest.from_file(str(SCRIPT), default_timeout=90)
        at.run()
        assert not at.exception, [exc.value for exc in at.exception]
    finally:
        sys.path[:] = original
        sys.modules.update(cached)

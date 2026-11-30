"""The viewer page loads only files the session serves and the pinned three.js build."""

import json
import re
from html.parser import HTMLParser

from reconstruct_anything.tuning.session import _STATIC, STATIC_DIR

THREE = "https://cdn.jsdelivr.net/npm/three@0.160.0/"
THREE_MODULE_SHA384 = "sha384-61S/Nu32S3E5+n+KpCOTb2eRYps6fVKm+9Gz1QBvSePFthb46f063Aa/qe/lykFZ"
ORBIT_CONTROLS_SHA384 = "sha384-qlO/ZugKPxAQUAvTlQoo0QECzxJIJySZmCF/DHdb2Xn/hHndFwX/vfUAC9Hbk6LP"


class _Scripts(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.sources: list[str] = []
        self.links: list[str] = []
        self.inline: list[tuple[str, str]] = []
        self._open: str | None = None

    def handle_starttag(self, tag, attrs):
        found = dict(attrs)
        if tag == "script":
            if "src" in found:
                self.sources.append(found["src"])
            else:
                self._open = found.get("type") or ""
        elif tag == "link" and "href" in found:
            self.links.append(found["href"])

    def handle_data(self, data):
        if self._open is not None:
            self.inline.append((self._open, data))

    def handle_endtag(self, tag):
        if tag == "script":
            self._open = None


def _page() -> _Scripts:
    parser = _Scripts()
    parser.feed(STATIC_DIR.joinpath("viewer.html").read_text(encoding="utf-8"))
    return parser


def test_viewer_page_references_only_served_files():
    page = _page()

    assert page.sources == [] and page.links == []
    importmaps = [json.loads(body) for kind, body in page.inline if kind == "importmap"]
    (importmap,) = importmaps
    assert importmap["imports"] == {
        "three": f"{THREE}build/three.module.js",
        "three/addons/": f"{THREE}examples/jsm/",
    }
    # Every three.js file the page loads is pinned by hash (computed from the published files).
    assert importmap["integrity"] == {
        f"{THREE}build/three.module.js": THREE_MODULE_SHA384,
        f"{THREE}examples/jsm/controls/OrbitControls.js": ORBIT_CONTROLS_SHA384,
    }
    modules = [body for kind, body in page.inline if kind == "module"]
    assert len(modules) == 1
    assert re.findall(r"/static/[\w.]+", modules[0]) == ["/static/viewer.js"]
    assert {kind for kind, _ in page.inline} == {"importmap", "module"}


def test_viewer_script_imports_only_three_and_the_filter():
    source = STATIC_DIR.joinpath("viewer.js").read_text(encoding="utf-8")

    imports = re.findall(r"""^import\b[^;]*?from\s+["']([^"']+)["']""", source, re.M)
    dynamic = re.findall(r"""import\(\s*`\./([\w.]+)""", source)
    assert sorted(imports) == ["three", "three/addons/controls/OrbitControls.js"]
    assert dynamic == ["filter.js"] and set(dynamic) <= set(_STATIC)
    assert "viewer.js" in _STATIC

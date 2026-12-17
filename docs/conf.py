"""Sphinx configuration for the samply documentation."""

import importlib.metadata
import json
import sys
from pathlib import Path

# Local extensions
sys.path.insert(0, str(Path(__file__).parent / "_ext"))

project = "samply"
author = "Dan Maljovec"
copyright = "2018, Dan Maljovec"

# The installed package is the source of truth for the version shown.
release = importlib.metadata.version("samply")
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sampler_pictures",
    "validation_plots",
]

# The validation page says when its saved measurements were made
_validation = json.loads((Path(__file__).parent / "validation" / "results.json").read_text())
rst_epilog = "\n".join(
    f".. |validation_{name}| replace:: {_validation[key]}"
    for name, key in [("version", "samply"), ("date", "date")]
)

master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autodoc_member_order = "bysource"
# Show callable defaults, like a sampler, by name rather than by repr
autodoc_preserve_defaults = True

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

# Figures drawn by the sampler_pictures extension
plot_formats = [("png", 100), ("hires.png", 200)]
plot_html_show_source_link = False
plot_html_show_formats = False

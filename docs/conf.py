"""Sphinx configuration for the samply documentation."""

import importlib.metadata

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
]

master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autodoc_member_order = "bysource"

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

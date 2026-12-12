"""Tests that samply reports the version of its installed distribution."""

from importlib.metadata import version

import samply


def test_version_matches_installed_metadata():
    assert samply.__version__ == version("samply")

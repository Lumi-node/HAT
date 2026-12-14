"""The package reports the version it was built and installed as."""

from importlib.metadata import version

import arms_hat


def test_version_matches_installed_metadata():
    assert arms_hat.__version__ == version("arms-hat")

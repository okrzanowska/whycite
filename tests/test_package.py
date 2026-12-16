import re

import whycite


def test_version_is_semver_string() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", whycite.__version__)

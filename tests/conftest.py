"""Compatibility for Streamlit 1.50's single-selection AppTest widgets."""

import pytest
from streamlit.testing.v1.element_tree import ButtonGroup


@pytest.fixture(autouse=True)
def app_test_accepts_single_segment(monkeypatch):
    original = ButtonGroup.indices.fget

    def indices(group):
        # AppTest 1.50 iterates the scalar label character by character.
        if isinstance(group.value, str):
            return [group.options.index(group.format_func(group.value))]
        if group.value is None:
            return []
        return original(group)

    monkeypatch.setattr(ButtonGroup, "indices", property(indices))

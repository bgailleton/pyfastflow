"""Quadrants field-backed DataHandle.

Author: B.G (11/2026)
"""

import quadrants as qd

from ._fields_handle import FieldsBuilderDataHandle


class QuadrantsDataHandle(FieldsBuilderDataHandle):
    """Handle backed by one Quadrants field."""

    _BACKEND_NAME = "quadrants"

    _backend = qd

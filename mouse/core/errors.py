"""Errors whose text can be shown to the user as it is."""


class MouseError(Exception):
    """Something went wrong. The message says what happened and what to do next."""


class Cancelled(Exception):
    """The user pressed Cancel."""

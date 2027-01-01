"""Public API. Keep the standalone language worker independent of the CPU solver."""

__all__ = ["Advisor"]


def __getattr__(name):
    if name == "Advisor":
        from .advisor import Advisor

        return Advisor
    raise AttributeError(name)

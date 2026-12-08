"""Small registry helper shared by every pluggable module of DecoyFS.

Every module (preprocessing, controls, rankers, confirmation, aggregation, policies, stability, comparators,
downstream models, metrics) keeps its methods in a registry: methods are selected by **name** and new ones are added
with a ``register_<module>`` function. Built-in methods can be selected but never removed or overwritten.
"""
from __future__ import annotations

import inspect


class Registry:
    """Name -> object mapping with protected built-ins and actionable error messages."""

    def __init__(self, kind):
        self.kind = kind
        self._items = {}
        self._builtin = set()

    def add_builtin(self, name, obj):
        self._items[name] = obj
        self._builtin.add(name)
        return obj

    def register(self, name, obj, overwrite=False):
        if not isinstance(name, str) or not name:
            raise ValueError(f"The {self.kind} name must be a non-empty string.")
        if name in self._builtin:
            raise ValueError(f"{name!r} is a built-in {self.kind} and cannot be replaced; use another name.")
        if name in self._items and not overwrite:
            raise ValueError(f"A {self.kind} called {name!r} already exists (use overwrite=True to replace it).")
        self._items[name] = obj

    def unregister(self, name):
        if name in self._builtin:
            raise ValueError(f"{name!r} is a built-in {self.kind}.")
        self._items.pop(name, None)

    def get(self, name):
        if name not in self._items:
            raise ValueError(f"Unknown {self.kind} {name!r}. Available: {self.names()}")
        return self._items[name]

    def is_builtin(self, name):
        return name in self._builtin

    def names(self):
        return sorted(self._items)

    def __contains__(self, name):
        return name in self._items


def call_filtered(fn, *args, **opts):
    """Call ``fn(*args, **opts)`` passing only the options that its signature accepts (all if it takes ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(*args)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **opts)
    return fn(*args, **{k: v for k, v in opts.items() if k in params})


def normalize_inline(items, register, is_builtin, kind):
    """Turn a mixed sequence of names / ``(name, fn)`` pairs / named functions / a ``{name: fn}`` dict into names.

    Inline functions are registered under their name (replacing a previous custom method of the same name; built-in
    names are protected), so ``DecoySelector(rankers=("anova", my_ranker))`` works without a separate registration.
    """
    if isinstance(items, str):
        return (items,)
    if isinstance(items, dict):
        items = list(items.items())
    names = []
    for it in items:
        if isinstance(it, str):
            names.append(it)
            continue
        if isinstance(it, (tuple, list)) and len(it) == 2 and isinstance(it[0], str) and callable(it[1]):
            name, fn = it
        elif callable(it):
            name, fn = getattr(it, "__name__", "<lambda>"), it
            if name == "<lambda>":
                raise ValueError(f"An anonymous function cannot be used as a {kind}; pass (name, fn) or a dict.")
        else:
            raise TypeError(f"A {kind} must be a name, a (name, function) pair or a named function; got {it!r}.")
        if is_builtin(name):
            raise ValueError(f"{name!r} is a built-in {kind}; give your function another name.")
        register(name, fn)
        names.append(name)
    return tuple(names)

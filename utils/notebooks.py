"""Let one file be both a notebook and a command line script.

Each analysis step in this repository is written as a notebook and
converted to ``scripts/<name>.py`` with nbconvert; ``run_all.sh`` runs the
converted script. That means the same code has to behave sensibly in two
places, and the difference is entirely in the command line.

As a script it must read ``sys.argv``, because the pipeline and the audit
pass real flags (``--output``, ``--write-window``, ``--null-repeats``).
Inside a Jupyter kernel ``sys.argv`` holds the kernel's own arguments,
something like ``-f /run/user/1000/jupyter/kernel-abc.json``, and argparse
exits with a usage error on the first unrecognised one. A notebook that
cannot run its own first cell is not a notebook.

So ``notebook_argv`` returns an empty list in a kernel, which makes
argparse fall back to every default, and ``None`` as a script, which makes
argparse read the real command line.
"""

from __future__ import annotations

__all__ = ["in_notebook", "notebook_argv", "run_step"]


def in_notebook() -> bool:
    """Return whether this code is running inside an IPython kernel.

    ``get_ipython`` is injected into builtins by IPython itself, so the
    check is its presence rather than an import: importing IPython would
    succeed in a plain script too, now that ipykernel is a dependency, and
    would answer the wrong question.

    A terminal IPython session is deliberately counted as a notebook. It
    has the same argv problem and the same absence of a real command line.

    Returns:
        True inside a Jupyter kernel or IPython shell, False otherwise.
    """
    try:
        get_ipython  # type: ignore[name-defined]  # noqa: B018, F821
    except NameError:
        return False
    return True


def notebook_argv() -> list[str] | None:
    """Return the argv to hand argparse, for whichever place this is.

    Returns:
        An empty list inside a notebook, so argparse takes every default
        and parses none of the kernel's own flags. None as a script, so
        argparse reads the real command line.
    """
    return [] if in_notebook() else None


def run_step(main, argv: list[str] | None = None) -> int:
    """Run a step's ``main`` the way its surroundings need.

    The converted script must exit non-zero when the step fails, or
    ``run_all.sh`` would carry on past a broken stage and the audit would
    be the first thing to notice. A notebook must not raise SystemExit on
    success, because Jupyter renders that as a traceback under the last
    cell and it reads like a crash.

    Both follow from the same rule: raise only on a non-zero status.

    Args:
        main: The step's main function, taking an argv list or None.
        argv: Override for the arguments, mostly for tests.

    Returns:
        The status main returned, when it is zero.

    Raises:
        SystemExit: When main returns a non-zero status.
    """
    # Not every step's main takes an argv list: some parse inside, some
    # take none at all. Passing one to those is a TypeError at the very
    # last line of an otherwise finished run, so ask the signature.
    import inspect

    wanted = argv if argv is not None else notebook_argv()
    takes_argv = bool(inspect.signature(main).parameters)
    status = int((main(wanted) if takes_argv else main()) or 0)
    if status:
        raise SystemExit(status)
    return status

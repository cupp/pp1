"""Shared pieces for the CS 110 (PP1) Spring 2027 lesson notebooks.

Builds on nbgen.py from Fall 2026: a lesson's builder makes a spec (a list of
cells) and calls nbgen.write. This module adds what Spring needs:

- SETUP_BASE, the start of every setup cell: the PASS/FAIL harness (written to
  the course style guide: type hints, lines of 88 characters or fewer), checks
  for variables and Grid pictures (for Lessons 1-5, before students write
  functions), checks for functions that draw or drive (Lesson 6 on), and the pp1
  devices, carried inside the cell so the notebook needs nothing else.
- summary(), the closing Summary cell that every Spring notebook ends with.
- finish_cell(), the "Before you leave" cell for hybrid lessons.

A lesson's setup cell is SETUP_BASE + its own test functions + SETUP_END.
"""
import base64
import pathlib
import zlib

from nbgen import d

HERE = pathlib.Path(__file__).resolve().parent


def find_pp1() -> pathlib.Path:
    """Return the path of pp1.py: beside this file, one folder up, or where the
    CS Curriculum project keeps it (claude/pp1-devices/)."""
    for path in (HERE / "pp1.py", HERE.parent / "pp1.py",
                 HERE.parents[1] / "pp1-devices" / "pp1.py"):
        if path.exists():
            return path
    raise FileNotFoundError("pp1.py not found beside pp1_common.py, one folder up, "
                            "or in claude/pp1-devices/")


def packed_pp1() -> str:
    """Return pp1.py compressed and base64-encoded, for the setup cell."""
    return base64.b64encode(zlib.compress(find_pp1().read_bytes(), 9)).decode()


HARNESS = r'''#@title Setup: run this cell first (don't edit) { display-mode: "form" }
import base64
import importlib
import math
import zlib
from collections.abc import Callable


def check(func: Callable[..., object], args: tuple, expected: object) -> bool:
    """Call func with args, compare the result with expected, print PASS or FAIL."""
    label = func.__name__ + "(" + ", ".join(repr(a) for a in args) + ")"
    try:
        actual = func(*args)
    except Exception as error:
        print("  FAIL ", label)
        print("        crashed with", type(error).__name__ + ":", error)
        return False
    if _same(actual, expected):
        print("  PASS ", label)
        return True
    print("  FAIL ", label)
    print("        expected:", repr(expected))
    print("        got:     ", repr(actual))
    if actual is None:
        print("        (Did you forget to return a value?)")
    return False


def check_that(label: str, ok: bool, detail: str = "") -> bool:
    """Print PASS or FAIL for a property that isn't a single expected value."""
    if ok:
        print("  PASS ", label)
    else:
        print("  FAIL ", label)
        if detail:
            print("        " + detail)
    return bool(ok)


def finish(title: str, results: list[bool]) -> bool:
    """Print the summary line for a checkpoint's tests."""
    if all(results):
        print("  >>> All tests pass. " + title + " complete!")
    else:
        print("  ", results.count(True), "of", len(results), "tests pass.")
    return all(results)


def _same(actual: object, expected: object) -> bool:
    """Return True if actual matches expected (floats only need to be close)."""
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        if isinstance(actual, bool):
            return False
        return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
    return type(actual) is type(expected) and actual == expected


def _hint(actual: object, expected: object) -> str:
    """Return a hint for a common way a value can be wrong, or ''."""
    if isinstance(expected, str) and isinstance(actual, str):
        if actual.replace(" ", "") == expected.replace(" ", ""):
            return "(Look closely at the spaces.)"
        if actual.lower() == expected.lower():
            return "(Look closely at capital letters.)"
        return ""
    if isinstance(expected, str):
        return "(Expected text, a string in quotes, but got a " + type(
            actual).__name__ + ".)"
    if isinstance(expected, (int, float)) and isinstance(actual, str):
        return "(Got text, not a number. Is the number inside quotes?)"
    return ""


def check_variable(name: str, expected: object) -> bool:
    """Print PASS or FAIL for the notebook variable called name."""
    label = name + " == " + repr(expected)
    if name not in globals():
        print("  FAIL ", label)
        print("        There is no variable named " + name + " yet.")
        print("        Run the cell above, and check the spelling: case matters.")
        return False
    actual = globals()[name]
    if _same(actual, expected):
        print("  PASS ", label)
        return True
    print("  FAIL ", label)
    print("        expected:", repr(expected))
    print("        got:     ", repr(actual))
    hint = _hint(actual, expected)
    if hint:
        print("        " + hint)
    return False
'''

DEVICE_LOADER_TEMPLATE = r'''

# --- the pp1 devices (Grid and Robot) ---
_PP1 = "@@PACKED@@"
with open("pp1.py", "wb") as _f:
    _f.write(zlib.decompress(base64.b64decode(_PP1)))
importlib.invalidate_caches()
import pp1

importlib.reload(pp1)
from pp1 import Grid, Robot, RobotCrash
'''

DEVICE_CHECKS = r'''

# --- checks for pictures on a Grid, and for functions that draw or drive ---
def _letters(rows: list[list], blank: object) -> list[str]:
    """Return each row as letters: '.' for blank, else the color's first letter."""
    return [" ".join("." if c == blank else str(c)[0].upper() for c in row)
            for row in rows]


def _show_pictures(want: list[list], got: list[list], blank: object) -> None:
    """Print the expected and actual pictures side by side."""
    a, b = _letters(want, blank), _letters(got, blank)
    width = max([len(s) for s in a] + [len("expected")])
    print("        " + "expected".ljust(width + 5) + "got")
    for left, right in zip(a, b):
        print("        " + left.ljust(width + 5) + right)


def _first_difference(want: list[list], got: list[list], blank: object) -> str:
    """Return a sentence about the first square where want and got differ."""
    def say(c: object) -> str:
        return "unpainted" if c == blank else repr(c)

    for y, (row_w, row_g) in enumerate(zip(want, got)):
        for x, (w, g) in enumerate(zip(row_w, row_g)):
            if w != g:
                return ("(" + str(x) + ", " + str(y) + ") should be " + say(w)
                        + " but is " + say(g))
    return ""


def check_picture(name: str, width: int, height: int,
                  expected: dict[tuple[int, int], str]) -> bool:
    """Print PASS or FAIL for the Grid in the variable called name.

    expected maps (x, y) to a color; every other pixel should be untouched.
    """
    label = name + ": the picture on a " + str(width) + " x " + str(height) + " grid"
    if name not in globals():
        print("  FAIL ", label)
        print("        There is no variable named " + name + " yet.")
        print("        Run the cell above, and check the spelling: case matters.")
        return False
    grid = globals()[name]
    if not isinstance(grid, Grid):
        print("  FAIL ", label)
        print("        " + name + " should be a Grid, but it is " + repr(grid))
        return False
    if (grid.width, grid.height) != (width, height):
        print("  FAIL ", label)
        print("        " + name + " is " + str(grid.width) + " x " + str(grid.height)
              + "; keep the line that makes the grid as it was given.")
        return False
    want = [[expected.get((x, y), "black") for x in range(width)]
            for y in range(height)]
    got = grid.rows()
    if got == want:
        print("  PASS ", label)
        return True
    print("  FAIL ", label)
    print("        pixel", _first_difference(want, got, "black"))
    _show_pictures(want, got, "black")
    return False


def check_grid(func: Callable[..., object], width: int, height: int,
               args: tuple, expected: Callable[[int, int], str | None]) -> bool:
    """Run func(grid, *args) on a new Grid with no picture, then compare.

    expected(x, y) gives the color each pixel should end up, or None for untouched.
    """
    label = (func.__name__ + "(Grid(" + str(width) + ", " + str(height) + ")"
             + "".join(", " + repr(a) for a in args) + ")")
    grid = Grid(width, height, show=False)
    try:
        func(grid, *args)
    except Exception as error:
        print("  FAIL ", label)
        print("        crashed with", type(error).__name__ + ":", error)
        return False
    want = [[expected(x, y) or "black" for x in range(width)] for y in range(height)]
    got = grid.rows()
    if got == want:
        print("  PASS ", label)
        return True
    print("  FAIL ", label)
    print("        pixel", _first_difference(want, got, "black"))
    _show_pictures(want, got, "black")
    return False


def check_robot(func: Callable[..., object], args: tuple,
                room: tuple[int, int] | str,
                expected: Callable[[int, int], str | None],
                end: tuple[int, int, str] | None = None,
                name: str | None = None) -> bool:
    """Run func(robot, *args) in a room, given as (width, height) or a map.

    expected(x, y) gives the paint each square should end up with, or None.
    end is (x, y, facing) for where the robot should finish, or None to skip.
    """
    if isinstance(room, tuple):
        robot = Robot(room[0], room[1], show=False)
        where = name or "Robot(" + str(room[0]) + ", " + str(room[1]) + ")"
    else:
        robot = Robot(world=room, show=False)
        where = name or "Robot(world=...)"
    label = func.__name__ + "(" + where + "".join(", " + repr(a) for a in args) + ")"
    try:
        func(robot, *args)
    except RobotCrash as error:
        print("  FAIL ", label)
        print("        the robot crashed:", error)
        print("        " + str(robot).replace("\n", "\n        "))
        return False
    except Exception as error:
        print("  FAIL ", label)
        print("        crashed with", type(error).__name__ + ":", error)
        return False
    want = [[None if robot.is_wall(x, y) else expected(x, y)
             for x in range(robot.width)] for y in range(robot.height)]
    got = robot.painted()
    if got != want:
        print("  FAIL ", label)
        print("        square", _first_difference(want, got, None))
        _show_pictures(want, got, None)
        return False
    if end is not None and (robot.x, robot.y, robot.facing) != end:
        print("  FAIL ", label)
        print("        the paint is right, but the robot should finish at ("
              + str(end[0]) + ", " + str(end[1]) + ") facing " + end[2]
              + "; it finished at (" + str(robot.x) + ", " + str(robot.y)
              + ") facing " + robot.facing)
        return False
    print("  PASS ", label)
    return True
'''

SETUP_END = r'''

print("Setup complete. Scroll down to Part 1.")
'''


def wrapped_literal(text: str, width: int = 76) -> str:
    """Return text as a parenthesized string literal split into short lines."""
    chunks = [text[i:i + width] for i in range(0, len(text), width)]
    return "(\n" + "\n".join('    "' + chunk + '"' for chunk in chunks) + "\n)"


def setup_base() -> str:
    """Return the start of a setup cell: harness, devices, and device checks."""
    loader = DEVICE_LOADER_TEMPLATE.replace('"@@PACKED@@"',
                                            wrapped_literal(packed_pp1()))
    return HARNESS + loader + DEVICE_CHECKS


INTRO_NOTE = (
    "**Checkpoints are for everyone.** **Stretch** problems are for pairs who "
    "finish early; skip them without guilt. If you're stuck on a checkpoint for "
    "more than a few minutes, open its hint, then ask."
)


def hint(text: str) -> tuple[str, str]:
    """Return a collapsed 'Stuck? Click for a hint' markdown cell."""
    return ("md", "<details><summary><b>Stuck? Click for a hint</b></summary>\n\n"
            + d(text) + "\n\n</details>")


def summary(patterns: str, mistakes: list[tuple[str, str]]) -> tuple[str, str]:
    """Return the closing Summary cell: the lesson's ideas, then common mistakes.

    mistakes is a list of (mistake, fix) pairs, shown as a table.
    """
    rows = "\n".join("| " + m + " | " + f + " |" for m, f in mistakes)
    return ("md", "# Summary\n\n*Reread this before quizzes and exams.*\n\n"
            + d(patterns) + "\n\n### Common mistakes\n\n| Mistake | Fix |\n"
            + "|---|---|\n" + rows)


def finish_cell(fname: str) -> tuple[str, str]:
    """Return the 'Before you leave' cell for a hybrid lesson."""
    return ("md", f"""
## Before you leave

1. Put both partners' names in the first cell.
2. Choose **Runtime > Restart session and run all** to check that everything
   runs from the top.
3. Choose **File > Download > Download .ipynb** and submit `{fname}` in Canvas
   by the end of the day. You get credit for working the session, not for
   finishing the stretch problems.
4. Hand in the exit ticket. It counts as attendance.

**Missed class?** Work through this notebook from the top on your own.
Everything said in class is written here.
""")

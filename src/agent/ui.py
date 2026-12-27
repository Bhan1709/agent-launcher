"""Console presentation helpers for the agent CLI.

Vendored (trimmed) from the Ren'Py photoreal VN converter's shared ``cli``
package so this package has no dependency on it. The Catppuccin Mocha palette,
status-message formats, table/kv/rule/step helpers, and the questionary style
match the original so the launcher looks the same.

Only the helpers the launcher uses are included; the shared package's
prompt-toolkit list browsing and tqdm progress machinery were dropped. The
``select`` picker therefore uses plain ``questionary`` behavior.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from types import MappingProxyType

import questionary
import typer
from questionary import Choice, Separator  # re-exported for consumers
from rich import box
from rich.console import Console
from rich.status import Status
from rich.table import Table
from rich.theme import Theme

# --------------------------------------------------------------------------- #
# Catppuccin Mocha theme                                                      #
# --------------------------------------------------------------------------- #

CATPPUCCIN_MOCHA: Mapping[str, str] = MappingProxyType(
    {
        "rosewater": "#f5e0dc",
        "flamingo": "#f2cdcd",
        "pink": "#f5c2e7",
        "mauve": "#cba6f7",
        "red": "#f38ba8",
        "maroon": "#eba0ac",
        "peach": "#fab387",
        "yellow": "#f9e2af",
        "green": "#a6e3a1",
        "teal": "#94e2d5",
        "sky": "#89dceb",
        "sapphire": "#74c7ec",
        "blue": "#89b4fa",
        "lavender": "#b4befe",
        "text": "#cdd6f4",
        "subtext1": "#bac2de",
        "subtext0": "#a6adc8",
        "overlay2": "#9399b2",
        "overlay1": "#7f849c",
        "overlay0": "#6c7086",
        "surface2": "#585b70",
        "surface1": "#45475a",
        "surface0": "#313244",
        "base": "#1e1e2e",
        "mantle": "#181825",
        "crust": "#11111b",
    }
)

CATPPUCCIN_THEME = Theme(
    {
        "bold": f"bold {CATPPUCCIN_MOCHA['text']}",
        "dim": CATPPUCCIN_MOCHA["overlay1"],
        "italic": f"italic {CATPPUCCIN_MOCHA['text']}",
        "red": CATPPUCCIN_MOCHA["red"],
        "green": CATPPUCCIN_MOCHA["green"],
        "yellow": CATPPUCCIN_MOCHA["yellow"],
        "blue": CATPPUCCIN_MOCHA["blue"],
        "magenta": CATPPUCCIN_MOCHA["mauve"],
        "cyan": CATPPUCCIN_MOCHA["sky"],
        "bright_red": CATPPUCCIN_MOCHA["red"],
        "bright_green": CATPPUCCIN_MOCHA["green"],
        "bright_yellow": CATPPUCCIN_MOCHA["yellow"],
        "bright_blue": CATPPUCCIN_MOCHA["blue"],
        "bright_magenta": CATPPUCCIN_MOCHA["mauve"],
        "bright_cyan": CATPPUCCIN_MOCHA["sky"],
        "rule.line": CATPPUCCIN_MOCHA["surface1"],
        "status.spinner": CATPPUCCIN_MOCHA["lavender"],
    }
)

console = Console(theme=CATPPUCCIN_THEME)

# Semantic aliases used by the helpers below.
CYAN = CATPPUCCIN_MOCHA["sky"]  # headings, commands, and step numbers
GREEN = CATPPUCCIN_MOCHA["green"]  # successful completion
RED = CATPPUCCIN_MOCHA["red"]  # errors
YELLOW = CATPPUCCIN_MOCHA["yellow"]  # warnings
BLUE = CATPPUCCIN_MOCHA["blue"]  # informational messages
SLATE = CATPPUCCIN_MOCHA["overlay1"]  # secondary details
LAVENDER = CATPPUCCIN_MOCHA["lavender"]  # active progress and prompts

# Custom questionary style matching the Rich color palette.
CUSTOM_STYLE = questionary.Style(
    [
        ("qmark", f"fg:{CYAN} bold"),  # cyan question mark
        ("pointer", f"fg:{CYAN} bold"),  # cyan » pointer
        ("highlighted", f"fg:{CYAN} bold"),  # cyan highlighted choice
        ("selected", f"fg:{GREEN} bold"),  # green selected answer
        ("answer", f"fg:{GREEN} bold"),  # green answer text
        ("separator", f"fg:{SLATE}"),  # slate separator lines
        ("instruction", f"fg:{SLATE} italic"),  # slate instruction text
    ]
)


# --------------------------------------------------------------------------- #
# Status messages                                                             #
# --------------------------------------------------------------------------- #


def _print_status(label: str, color: str, message: str) -> None:
    """Print a labeled status message with aligned continuation lines."""
    continuation = "\n" + " " * (len(label) + 1)
    console.print(f"[{color}]{label}[/{color}] {message.replace('\n', continuation)}")


def success(message: str) -> None:
    """Print a successful completion message."""
    _print_status("[OK]", GREEN, message)


def error(message: str) -> None:
    """Print an error message."""
    _print_status("[ERROR]", RED, message)


def warning(message: str) -> None:
    """Print a warning message."""
    _print_status("[WARNING]", YELLOW, message)


def note(message: str) -> None:
    """Print a secondary note for supporting context."""
    _print_status("[NOTE]", SLATE, message)


def info(message: str) -> None:
    """Print an informational message."""
    _print_status("[INFO]", BLUE, message)


@contextmanager
def loading(message: str) -> Iterator[Status]:
    """Show a transient Rich ``dots`` spinner while an operation is running."""
    with console.status(
        f"[{LAVENDER}]{message}[/{LAVENDER}]",
        spinner="dots",
        spinner_style=LAVENDER,
    ) as status:
        yield status


# --------------------------------------------------------------------------- #
# Phase dividers and structured output                                        #
# --------------------------------------------------------------------------- #


def rule(title: str) -> None:
    """Print a sleek horizontal rule for a major phase (like uv/ruff)."""
    console.rule(f"[{CYAN}]{title}[/{CYAN}]")


def step(number: int | str, message: str) -> None:
    """Print a numbered top-level step."""
    console.print(f"[{CYAN}]{number}.[/{CYAN}] {message}")


def kv(key: str, value: str) -> None:
    """Print an indented key-value pair with a dim key and highlighted value."""
    console.print(f"  [{SLATE}]{key}:[/{SLATE}] [{CYAN}]{value}[/{CYAN}]")


def print_table(title: str, columns: list[str], rows: list[list[str]]) -> None:
    """Print a clean, color-coded table."""
    table = Table(
        title=title,
        title_style=f"bold {CYAN}",
        header_style="bold",
        box=box.ROUNDED,
        show_lines=False,
        show_edge=False,
        pad_edge=False,
        padding=(0, 1),
    )
    for column in columns:
        table.add_column(column, overflow="fold")
    for row in rows:
        table.add_row(*[str(cell) for cell in row])
    console.print(table)


# --------------------------------------------------------------------------- #
# Interactive selection                                                       #
# --------------------------------------------------------------------------- #


def select(
    message: str,
    choices: Sequence[str | Choice],
    default: str | None = None,
    use_shortcuts: bool = False,
) -> str | None:
    """Ask the user to pick one option from a list.

    Set ``use_shortcuts=True`` for short lists where single-key selection is
    preferred (this is what the profile picker uses). Accepts plain strings,
    :class:`questionary.Choice`, and :class:`questionary.Separator` for
    grouping. Returns ``None`` if the user cancels (Ctrl+C / EOF).
    """
    try:
        question = questionary.select(
            message,
            choices=list(choices),
            default=default,
            use_shortcuts=use_shortcuts,
            style=CUSTOM_STYLE,
        )
        return question.ask()
    except (KeyboardInterrupt, EOFError):
        console.print()
        return None


# --------------------------------------------------------------------------- #
# Typer app factory                                                           #
# --------------------------------------------------------------------------- #


def create_app(help: str, *, invoke_without_command: bool = False) -> typer.Typer:
    """Create a typer app with consistent settings."""
    return typer.Typer(help=help, invoke_without_command=invoke_without_command)


__all__ = [
    "BLUE",
    "CATPPUCCIN_MOCHA",
    "CATPPUCCIN_THEME",
    "CYAN",
    "GREEN",
    "LAVENDER",
    "RED",
    "SLATE",
    "YELLOW",
    "Choice",
    "Separator",
    "console",
    "create_app",
    "error",
    "info",
    "kv",
    "loading",
    "note",
    "print_table",
    "rule",
    "select",
    "step",
    "success",
    "warning",
]

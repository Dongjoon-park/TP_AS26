"""
Console output utilities for user-facing messages.

This module provides a clean separation between:
- User-facing console output (progress, results, summaries)
- Internal logging (debugging, monitoring, errors)

Usage:
    from nettlm_dse.common.utils.console import console

    console.header("DSE Execution")
    console.info("Processing layer group 0...")
    console.success("Completed successfully!")
    console.error("Failed to load configuration")
"""

import sys


class Console:
    """
    Console output manager for user-facing messages.

    Provides formatted output with consistent styling for:
    - Headers and separators
    - Progress indicators
    - Success/error messages
    - Summaries and results
    """

    def __init__(self, width: int = 60, quiet: bool = False):
        """
        Initialize console output manager.

        Args:
            width: Width of separator lines and headers
            quiet: If True, suppress all console output
        """
        self.width = width
        self.quiet = quiet

    def _print(self, message: str = "", end: str = "\n"):
        """Internal print wrapper that respects quiet mode."""
        if not self.quiet:
            print(message, end=end, flush=True)

    def header(self, title: str, emoji: str = ""):
        """
        Print a formatted header with separators.

        Args:
            title: Header title text
            emoji: Optional emoji prefix

        Example:
            console.header("DSE EXECUTION", "🚀")
            # Output:
            # ============================================================
            # 🚀 DSE EXECUTION
            # ============================================================
        """
        self._print(f"\n{'=' * self.width}")
        display_title = f"{emoji} {title}" if emoji else title
        self._print(display_title)
        self._print(f"{'=' * self.width}")

    def separator(self, char: str = "="):
        """Print a separator line."""
        self._print(f"{char * self.width}")

    def info(self, message: str, indent: int = 0):
        """
        Print an informational message.

        Args:
            message: Message to display
            indent: Number of spaces to indent (default: 0)
        """
        prefix = " " * indent
        self._print(f"{prefix}{message}")

    def success(self, message: str, emoji: str = "✅", indent: int = 0):
        """
        Print a success message.

        Args:
            message: Success message
            emoji: Success emoji (default: ✅)
            indent: Number of spaces to indent (default: 0)
        """
        prefix = " " * indent
        self._print(f"{prefix}{emoji} {message}")

    def error(self, message: str, emoji: str = "❌", indent: int = 0):
        """
        Print an error message.

        Args:
            message: Error message
            emoji: Error emoji (default: ❌)
            indent: Number of spaces to indent (default: 0)
        """
        prefix = " " * indent
        self._print(f"{prefix}{emoji} {message}", end="")
        # Also write to stderr for proper error handling
        if not self.quiet:
            print(file=sys.stderr)

    def warning(self, message: str, emoji: str = "⚠️", indent: int = 0):
        """
        Print a warning message.

        Args:
            message: Warning message
            emoji: Warning emoji (default: ⚠️)
            indent: Number of spaces to indent (default: 0)
        """
        prefix = " " * indent
        self._print(f"{prefix}{emoji} {message}")

    def progress(self, message: str, emoji: str = "🔄", indent: int = 0):
        """
        Print a progress indicator.

        Args:
            message: Progress message
            emoji: Progress emoji (default: 🔄)
            indent: Number of spaces to indent (default: 0)
        """
        prefix = " " * indent
        self._print(f"{prefix}{emoji} {message}")

    def result(self, label: str, value: str, indent: int = 3):
        """
        Print a key-value result.

        Args:
            label: Result label
            value: Result value
            indent: Indentation level

        Example:
            console.result("Workspace", "my_experiment")
            # Output:
            #    Workspace: my_experiment
        """
        prefix = " " * indent
        self._print(f"{prefix}{label}: {value}")

    def section(self, title: str, emoji: str = "📊"):
        """
        Print a section divider.

        Args:
            title: Section title
            emoji: Section emoji
        """
        self._print(f"\n{emoji} {title}")
        self._print(f"{'-' * self.width}")

    def newline(self, count: int = 1):
        """Print one or more newlines."""
        for _ in range(count):
            self._print()


# Global console instance for convenient access
console = Console()


def set_quiet_mode(quiet: bool):
    """
    Enable or disable quiet mode globally.

    Args:
        quiet: If True, suppress all console output
    """
    global console
    console.quiet = quiet

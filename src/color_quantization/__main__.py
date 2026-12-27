"""Module entrypoint: launches Studio GUI with no args, or CLI with subcommands."""

from __future__ import annotations

import sys

_CLI_COMMANDS = {"run", "batch", "benchmark", "presets", "-h", "--help"}


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in _CLI_COMMANDS:
        from .cli import main as cli_main

        return cli_main(sys.argv[1:])

    from .ui.app import main as gui_main

    return gui_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())

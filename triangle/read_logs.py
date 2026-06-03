#!/usr/bin/env python3
"""Inspect generated debate log files."""

from __future__ import annotations

import argparse
from pathlib import Path


class LogReader:
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_files = sorted(self.log_dir.glob("*.log"), key=lambda path: path.stat().st_mtime, reverse=True) if self.log_dir.exists() else []

    def list_logs(self) -> None:
        if not self.log_files:
            print("No log files were found.")
            return

        print("\nAvailable log files:")
        for index, log_file in enumerate(self.log_files, 1):
            size_kb = log_file.stat().st_size / 1024
            print(f"{index:2d}. {log_file.name} ({size_kb:.1f} KB)")

    def resolve_log(self, selector: str | None) -> Path | None:
        if not self.log_files:
            print("No log files were found.")
            return None

        if not selector:
            return self.log_files[0]

        if selector.isdigit():
            index = int(selector)
            if 1 <= index <= len(self.log_files):
                return self.log_files[index - 1]
            print(f"Invalid index {index}. Use a number between 1 and {len(self.log_files)}.")
            return None

        path = Path(selector)
        if not path.exists():
            path = self.log_dir / selector
        if not path.exists():
            print(f"File not found: {selector}")
            return None
        return path

    def show_log(self, selector: str | None, limit: int | None = None) -> None:
        log_file = self.resolve_log(selector)
        if log_file is None:
            return

        print(f"\nShowing: {log_file}\n")
        count = 0
        with log_file.open("r", encoding="utf-8", errors="replace") as file:
            for line in file:
                print(line.rstrip())
                count += 1
                if limit and count >= limit:
                    print(f"\n... displayed {limit} lines; use --limit to show more.")
                    break
        print(f"\nTotal displayed lines: {count}")

    def search(self, pattern: str, selector: str | None = None) -> None:
        files = [self.resolve_log(selector)] if selector else self.log_files
        files = [path for path in files if path is not None]
        total_matches = 0

        for log_file in files:
            matches = []
            with log_file.open("r", encoding="utf-8", errors="replace") as file:
                for line_number, line in enumerate(file, 1):
                    if pattern.lower() in line.lower():
                        matches.append((line_number, line.rstrip()))

            if matches:
                print(f"\n{log_file.name}:")
                for line_number, line in matches:
                    print(f"  {line_number}: {line}")
                total_matches += len(matches)

        print(f"\nTotal matches: {total_matches}")

    def stats(self, selector: str | None = None) -> None:
        log_file = self.resolve_log(selector)
        if log_file is None:
            return

        levels = {"DEBUG": 0, "INFO": 0, "WARNING": 0, "ERROR": 0, "CRITICAL": 0}
        errors = []
        rounds = 0

        with log_file.open("r", encoding="utf-8", errors="replace") as file:
            for line in file:
                for level in levels:
                    if f" - {level} - " in line:
                        levels[level] += 1
                if "ERROR" in line or "CRITICAL" in line:
                    errors.append(line.rstrip())
                if "--- ROUND" in line:
                    rounds += 1

        print(f"\nLog analysis: {log_file.name}")
        print(f"Rounds: {rounds}")
        print("Levels:")
        for level, count in levels.items():
            print(f"  {level}: {count}")
        if errors:
            print("\nErrors:")
            for error in errors[:10]:
                print(f"  {error}")
        else:
            print("\nNo errors found.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect generated debate logs.")
    parser.add_argument("--dir", default="logs", help="Directory containing log files.")
    parser.add_argument("--list", action="store_true", help="List available logs.")
    parser.add_argument("--show", nargs="?", const="", help="Show a log by index, name, or path. Defaults to the newest log.")
    parser.add_argument("--limit", type=int, help="Limit displayed lines when using --show.")
    parser.add_argument("--search", help="Search logs for a text pattern.")
    parser.add_argument("--stats", nargs="?", const="", help="Show statistics for a log. Defaults to the newest log.")
    args = parser.parse_args()

    reader = LogReader(args.dir)
    if args.list:
        reader.list_logs()
    elif args.show is not None:
        reader.show_log(args.show, args.limit)
    elif args.search:
        reader.search(args.search)
    elif args.stats is not None:
        reader.stats(args.stats)
    else:
        reader.list_logs()


if __name__ == "__main__":
    main()

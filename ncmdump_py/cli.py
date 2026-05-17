from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .ncmcrypt import NeteaseCrypt

VERSION = "1.5.1"


def _process_file(file_path: Path, output_dir: Path | None, remove_source: bool) -> None:
    if not file_path.exists():
        print(f"[Error] '{file_path}' does not exist.", file=sys.stderr)
        return

    if file_path.suffix != ".ncm":
        return

    crypt = None
    try:
        crypt = NeteaseCrypt(file_path)
        dump_path = crypt.dump(output_dir)
        crypt.fix_metadata()
        print(f"[Done] '{file_path}' -> '{dump_path}'")
        if remove_source:
            file_path.unlink()
            print("Removed source file as required.")
    except ValueError as exc:
        print(f"[Exception] {exc} '{file_path}'", file=sys.stderr)
    except Exception:
        print(f"[Error] Unexpected exception while processing file: {file_path}", file=sys.stderr)
    finally:
        if crypt is not None:
            crypt.close()


def _process_directory(
    source_dir: Path,
    output_dir: Path | None,
    recursive: bool,
    remove_source: bool,
) -> None:
    if recursive:
        for path in source_dir.rglob("*"):
            if not path.is_file():
                continue
            relative_path = path.relative_to(source_dir)
            base_dir = output_dir if output_dir is not None else source_dir
            destination_dir = base_dir / relative_path.parent
            destination_dir.mkdir(parents=True, exist_ok=True)
            _process_file(path, destination_dir, remove_source)
    else:
        for path in source_dir.iterdir():
            if path.is_file():
                _process_file(path, output_dir, remove_source)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ncmdump", add_help=True)
    parser.add_argument("-d", "--directory", help="Process files in a folder")
    parser.add_argument("-r", "--recursive", action="store_true", help="Process files recursively")
    parser.add_argument("-o", "--output", help="Output folder (default: original file folder)")
    parser.add_argument("-v", "--version", action="store_true", help="Print version information")
    parser.add_argument("-m", "--remove", action="store_true", help="Remove original file if done")
    parser.add_argument("filenames", nargs="*", help="Input files")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"ncmdump version {VERSION}")
        return 0

    if not args.directory and not args.filenames:
        parser.print_help()
        return 1

    if args.recursive and not args.directory:
        print("[Error] -r option requires -d option.", file=sys.stderr)
        return 1

    output_dir = Path(args.output) if args.output else None
    if output_dir is not None:
        if output_dir.exists() and not output_dir.is_dir():
            print(f"[Error] '{output_dir}' is not a valid directory.", file=sys.stderr)
            return 1
        output_dir.mkdir(parents=True, exist_ok=True)

    if args.directory:
        source_dir = Path(args.directory)
        if not source_dir.is_dir():
            print(f"[Error] '{source_dir}' is not a valid directory.", file=sys.stderr)
            return 1
        _process_directory(source_dir, output_dir, args.recursive, args.remove)
        return 0

    for file_name in args.filenames:
        file_path = Path(file_name)
        if not file_path.is_file():
            print(f"[Error] '{file_path}' is not a valid file.", file=sys.stderr)
            continue
        _process_file(file_path, output_dir, args.remove)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

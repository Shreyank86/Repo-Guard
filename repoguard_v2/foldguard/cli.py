"""python -m foldguard.cli index --path <folder>
python -m foldguard.cli ask --path <folder> --question "..." """

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="foldguard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_index = sub.add_parser("index", help="index a folder")
    p_index.add_argument("--path", required=True)
    p_ask = sub.add_parser("ask", help="ask a question about a folder")
    p_ask.add_argument("--path", required=True)
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--debug", action="store_true", help="also print every claim's verdict")
    args = ap.parse_args(argv)

    folder = Path(args.path).resolve()
    if not folder.is_dir():
        ap.error(f"not a folder: {folder}")
    if args.cmd == "index":
        from foldguard.index import index_folder  # noqa: PLC0415
        idx = index_folder(folder)
        print(json.dumps({"files": len(idx.files), "chunks": len(idx.chunks), "python_symbols": len(idx.symbols),
                          "skipped": len(idx.skipped)}, indent=2))
        return
    from foldguard.pipeline import FolderGuard  # noqa: PLC0415
    result = FolderGuard(folder).ask(args.question)
    print(result["text"])
    if args.debug:
        print(json.dumps(result["claims"], indent=2))


if __name__ == "__main__":
    main()

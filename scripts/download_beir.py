from __future__ import annotations

import argparse

from ingestion.beir_loader import resolve_or_download_beir_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a BEIR dataset")
    parser.add_argument("--dataset", default="fiqa", help="BEIR dataset name")
    parser.add_argument("--beir-root", default="data/beir", help="Download root directory")
    parser.add_argument("--force-download", action="store_true", help="Force re-download")
    args = parser.parse_args()

    data_folder = resolve_or_download_beir_dataset(
        dataset=args.dataset,
        beir_root=args.beir_root,
        force_download=bool(args.force_download),
    )
    print(data_folder)


if __name__ == "__main__":
    main()

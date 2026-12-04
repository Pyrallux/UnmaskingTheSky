from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import time
from datetime import datetime
from urllib.parse import urlencode

import requests

SEARCH_URL = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
DATA_URL = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci"
SKYVISION_URL = "http://skyvision.caltech.edu/queue/{date}?format=csv"
COLUMNS = (
    "filefracday,field,ccdid,qid,filtercode,imgtypecode,obsdate,expid,"
    "infobits,seeing,airmass,maglimit,ra,dec"
)
FILTER_NAMES = {
    "zg": "FILTER_ZTF_G",
    "zr": "FILTER_ZTF_R",
    "zi": "FILTER_ZTF_I",
}


def _skyvision_row(parts: list[str], args) -> dict | None:
    if len(parts) < 16:
        return None
    expected_filter = FILTER_NAMES.get(args.filter, args.filter)
    if parts[5] != str(args.field).zfill(6):
        return None
    if parts[12] != expected_filter or parts[13] != "COMPLETE":
        return None
    if str(args.program) != parts[4] or str(args.sequence) != parts[3]:
        return None
    base = parts[2]
    if not base.startswith("ztf_"):
        return None
    pieces = base.split("_")
    if len(pieces) < 4:
        return None
    return {
        "filefracday": pieces[1],
        "field": str(args.field),
        "ccdid": str(args.ccd),
        "qid": str(args.qid),
        "filtercode": args.filter,
        "imgtypecode": "o",
        "obsdate": f"{parts[0]} {parts[1]}",
        "expid": pieces[3],
    }


def fetch_skyvision_rows(args, session: requests.Session) -> list[dict]:
    url = SKYVISION_URL.format(date=args.date)
    for attempt in range(args.retries):
        try:
            response = session.get(url, timeout=args.timeout)
            response.raise_for_status()
            break
        except requests.RequestException as error:
            if attempt == args.retries - 1:
                raise SystemExit(f"skyvision log failed: {error}") from error
            wait = 2**attempt
            print(f"skyvision failed ({error}); retrying in {wait}s")
            time.sleep(wait)

    rows = []
    for line in response.text.splitlines():
        row = _skyvision_row(line.split(), args)
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda row: row["obsdate"])
    return rows


def _longest_sequence(rows: list[dict], max_gap: float) -> list[dict]:
    if not rows:
        return rows
    sorted_rows = sorted(rows, key=lambda row: str(row.get("obsdate", "")))
    groups = []
    current = [sorted_rows[0]]
    previous = datetime.strptime(
        str(sorted_rows[0]["obsdate"])[:19],
        "%Y-%m-%d %H:%M:%S",
    )
    for row in sorted_rows[1:]:
        timestamp = datetime.strptime(
            str(row["obsdate"])[:19],
            "%Y-%m-%d %H:%M:%S",
        )
        if (timestamp - previous).total_seconds() <= max_gap:
            current.append(row)
        else:
            groups.append(current)
            current = [row]
        previous = timestamp
    groups.append(current)
    return max(groups, key=len)


def _clean_irsa_row(raw: dict) -> dict:
    return {
        str(key).strip(): (value.strip() if isinstance(value, str) else value)
        for key, value in raw.items()
    }


def _valid_file_fraction_day(row: dict, date: str) -> bool:
    value = row.get("filefracday")
    if not value:
        return False
    fraction = str(value).split(".")[0].zfill(14)
    if not fraction.isdigit():
        return False
    if date and fraction[:8] != date.replace("-", ""):
        return False
    return True


def _parse_irsa_rows(text: str, args) -> list[dict]:
    rows = []
    reader = csv.DictReader(
        io.StringIO(
            "\n".join(
                line for line in text.splitlines() if not line.startswith("#")
            )
        )
    )
    for raw in reader:
        row = _clean_irsa_row(raw)
        if not _valid_file_fraction_day(row, args.date):
            continue
        rows.append(row)
    return rows


def fetch_irsa_rows(args, session: requests.Session) -> list[dict]:
    filter_expression = (
        f"field={args.field} AND ccdid={args.ccd} AND qid={args.qid} "
        f"AND filtercode='{args.filter}'"
    )
    query_parameters = {
        "POS": f"{args.ra},{args.dec}",
        "SIZE": str(args.search_size),
        "WHERE": filter_expression,
        "COLUMNS": COLUMNS,
        "CT": "csv",
    }
    for attempt in range(args.retries):
        try:
            response = session.get(
                SEARCH_URL,
                params=query_parameters,
                timeout=args.timeout,
            )
            response.raise_for_status()
            text = response.text
            break
        except requests.RequestException as error:
            if attempt == args.retries - 1:
                raise SystemExit(f"IRSA search failed: {error}") from error
            wait = 2**attempt
            print(f"search failed ({error}); retrying in {wait}s")
            time.sleep(wait)
    rows = _parse_irsa_rows(text, args)
    return _longest_sequence(rows, args.max_gap)


def build_url(row: dict, args) -> str:
    fraction = str(row["filefracday"]).split(".")[0].zfill(14)
    year, month_day, fraction_day = (
        fraction[:4],
        fraction[4:8],
        fraction[8:14],
    )
    field = int(float(row.get("field", args.field)))
    ccd = int(float(row.get("ccdid", args.ccd)))
    qid = int(float(row.get("qid", args.qid)))
    filtercode = row.get("filtercode", args.filter)
    imgtypecode = row.get("imgtypecode") or "o"
    path = (
        f"{DATA_URL}/{year}/{month_day}/{fraction_day}/"
        f"ztf_{fraction}_{field:06d}_{filtercode}_c{ccd:02d}_{imgtypecode}_q{qid}_sciimg.fits"
    )
    if args.cutout_arcsec > 0:
        path += "?" + urlencode(
            {
                "center": f"{args.ra},{args.dec}",
                "size": f"{args.cutout_arcsec}arcsec",
            }
        )
    return path


def _write_response(response, path: str) -> None:
    with open(path, "wb") as handle:
        handle.writelines(response.iter_content(chunk_size=1 << 20))


def _finish_download(partial: str, destination: str) -> None:
    with open(partial, "rb") as handle:
        magic = handle.read(2)
    if magic == b"\x1f\x8b":
        with (
            gzip.open(partial, "rb") as source,
            open(destination, "wb") as target,
        ):
            target.write(source.read())
        os.remove(partial)
    else:
        os.replace(partial, destination)


def download(
    url: str, destination: str, session: requests.Session, args
) -> bool:
    if (
        os.path.exists(destination)
        and os.path.getsize(destination) > 0
        and not args.overwrite
    ):
        print(f"skip existing {os.path.basename(destination)}")
        return True
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    partial = destination + ".part"
    for attempt in range(args.retries):
        try:
            with session.get(
                url, stream=True, timeout=args.timeout
            ) as response:
                if response.status_code == 404:
                    print(f"404 {url}")
                    return False
                response.raise_for_status()
                _write_response(response, partial)
            _finish_download(partial, destination)
            size_mb = os.path.getsize(destination) / 1e6
            print(f"wrote {os.path.basename(destination)} ({size_mb:.2f} MB)")
            return True
        except requests.RequestException as error:
            if os.path.exists(partial):
                os.remove(partial)
            if attempt == args.retries - 1:
                print(f"failed {url}: {error}")
                return False
            wait = 2**attempt
            print(f"download failed ({error}); retrying in {wait}s")
            time.sleep(wait)
    return False


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/ztf_20190529")
    parser.add_argument("--ra", type=float, default=255.8535)
    parser.add_argument("--dec", type=float, default=12.0503)
    parser.add_argument("--field", type=int, default=535)
    parser.add_argument("--ccd", type=int, default=11)
    parser.add_argument("--qid", type=int, default=3)
    parser.add_argument("--filter", default="zr")
    parser.add_argument("--date", default="2019-05-29")
    parser.add_argument(
        "--source",
        choices=("skyvision", "irsa"),
        default="irsa",
        help="irsa: metadata search; skyvision: nightly queue log",
    )
    parser.add_argument(
        "--max-gap",
        type=float,
        default=600.0,
        help="IRSA fallback: maximum seconds between consecutive frames",
    )
    parser.add_argument(
        "--program",
        type=int,
        default=3,
        help="skyvision program ID for the 142-frame run",
    )
    parser.add_argument(
        "--sequence",
        type=int,
        default=0,
        help="skyvision sequence ID for the 142-frame run",
    )
    parser.add_argument(
        "--search-size",
        type=float,
        default=0.2,
        help="IRSA search radius in degrees",
    )
    parser.add_argument(
        "--cutout-arcsec",
        type=float,
        default=600.0,
        help="0 downloads full quadrants",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _fetch_rows(args, session: requests.Session) -> list[dict]:
    if args.source != "skyvision":
        return fetch_irsa_rows(args, session)
    try:
        return fetch_skyvision_rows(args, session)
    except SystemExit as error:
        print(f"warning: {error}; falling back to IRSA")
        return fetch_irsa_rows(args, session)


def _write_manifests(args, manifest: list[dict]) -> None:
    os.makedirs(args.out, exist_ok=True)
    with open(
        os.path.join(args.out, "manifest.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {"query": vars(args), "exposures": manifest}, handle, indent=2
        )
    if args.dry_run:
        return
    with open(
        os.path.join(args.out, "manifest.csv"),
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)


def main() -> None:
    args = _parse_args()
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "UnmaskingTheSky/0.1 (course project)"}
    )
    rows = _fetch_rows(args, session)
    rows.sort(
        key=lambda row: str(row.get("obsdate") or row.get("filefracday", ""))
    )
    rows = rows[args.start :]
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(
            "IRSA returned no rows; check the field/CCD/quadrant/filter/date"
        )

    print(f"{len(rows)} exposures")
    frames_dir = os.path.join(args.out, "frames")
    manifest = []
    for index, row in enumerate(rows):
        url = build_url(row, args)
        fraction = str(row["filefracday"]).split(".")[0].zfill(14)
        destination = os.path.join(frames_dir, f"ztf_{fraction}.fits")
        manifest.append(
            {
                "path": destination,
                "url": url,
                "filefracday": fraction,
                "obsdate": row.get("obsdate"),
                "expid": row.get("expid"),
                "seeing": row.get("seeing"),
                "airmass": row.get("airmass"),
                "maglimit": row.get("maglimit"),
            }
        )
        if args.dry_run:
            print(f"{index:3d} {url}")
            continue
        download(url, destination, session, args)
    _write_manifests(args, manifest)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

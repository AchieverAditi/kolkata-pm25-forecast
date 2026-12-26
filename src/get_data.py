"""Download the two UCI datasets (both CC BY 4.0) into data/raw/ and unzip them.

Run:  python src/get_data.py
Beijing PM2.5 (UCI 381): hourly, 2010-2014, one US Embassy station.
PM2.5 of Five Chinese Cities (UCI 394): hourly, 2010-2015.
Credit: UCI Machine Learning Repository, donated by Song Chen, licensed CC BY 4.0.
If a file is not a real zip (the five-cities page also mentions .rar), the script says so and you
download it by hand from the dataset page and unpack it into the folder shown.
"""
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

DATASETS = {
    "beijing": "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip",
    "five_cities": "https://archive.ics.uci.edu/static/public/394/pm2+5+data+of+five+chinese+cities.zip",
}
HEADERS = {"User-Agent": "air-quality-forecast-student-project/0.1"}


def download(url, dest, urlopen=urllib.request.urlopen, attempts=3, sleep=time.sleep):
    request = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=60) as response:
                data = response.read()
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(data)
            return len(data)
        except OSError as err:                      # URLError, timeouts and connection errors are OSErrors
            if attempt == attempts:
                raise
            print(f"  attempt {attempt} failed ({type(err).__name__}); retrying")
            sleep(5 * attempt)


def unpack(zip_path, out_dir):
    """Return the list of (name, size) extracted, or None if the file is not a zip."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(out_dir)
            return [(i.filename, i.file_size) for i in zf.infolist() if not i.is_dir()]
    except zipfile.BadZipFile:
        return None


def main(root="data/raw"):
    problems = 0
    for name, url in DATASETS.items():
        out = Path(root) / name
        zip_path = Path(root) / f"{name}.zip"
        print(f"{name}: downloading {url}")
        try:
            size = download(url, zip_path)
        except OSError as err:
            print(f"  FAILED: {err}. Download it by hand from the UCI page and unpack into {out}")
            problems += 1
            continue
        files = unpack(zip_path, out)
        if files is None:
            print(f"  downloaded {size} bytes, but it is not a zip file. Open the UCI page, download it by hand,")
            print(f"  unpack it (7-Zip opens .rar) into {out}")
            problems += 1
            continue
        print(f"  downloaded {size:,} bytes, unpacked {len(files)} files into {out}:")
        for fname, fsize in files:
            print(f"    {fname}  ({fsize:,} bytes)")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()

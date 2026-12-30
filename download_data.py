"""Download the UCI HAR dataset (about 60 MB) into data/."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"


def extract(content, target):
    """The download is a zip with the real dataset zip inside it."""
    with zipfile.ZipFile(io.BytesIO(content)) as outer:
        names = outer.namelist()
        if "UCI HAR Dataset.zip" in names:
            return extract(outer.read("UCI HAR Dataset.zip"), target)
        outer.extractall(target, [n for n in names if n.startswith("UCI HAR Dataset/")])


if __name__ == "__main__":
    if Path("data/UCI HAR Dataset/train").exists():
        sys.exit("The dataset is already in data/.")
    print("Downloading...")
    with urllib.request.urlopen(URL, timeout=120) as response:
        extract(response.read(), Path("data"))
    print("Saved to data/UCI HAR Dataset")

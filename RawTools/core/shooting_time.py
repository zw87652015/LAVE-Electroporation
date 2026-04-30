import os
import datetime
import subprocess
import sys
from typing import Optional


_EXIFTOOL_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _try_get_datetime_from_exiftool(file_path: str) -> Optional[datetime.datetime]:
    try:
        creationflags = 0
        if sys.platform.startswith("win"):
            creationflags = subprocess.CREATE_NO_WINDOW

        completed = subprocess.run(
            [
                "exiftool",
                "-s",
                "-s",
                "-s",
                "-DateTimeOriginal",
                "-CreateDate",
                "-MediaCreateDate",
                "-TrackCreateDate",
                "-d",
                _EXIFTOOL_DATE_FORMAT,
                file_path,
            ],
            capture_output=True,
            text=True,
            check=False,
            creationflags=creationflags,
        )

        if completed.returncode != 0:
            return None

        stdout = (completed.stdout or "").strip()
        if not stdout:
            return None

        first_line = stdout.splitlines()[0].strip()
        if not first_line:
            return None

        return datetime.datetime.strptime(first_line, _EXIFTOOL_DATE_FORMAT)
    except FileNotFoundError:
        return None
    except Exception:
        return None


def get_best_shooting_datetime(file_path: str) -> datetime.datetime:
    dt = _try_get_datetime_from_exiftool(file_path)
    if dt is not None:
        return dt

    mtime = os.path.getmtime(file_path)
    return datetime.datetime.fromtimestamp(mtime)


def get_best_shooting_datetime_str(file_path: str, fmt: str) -> str:
    return get_best_shooting_datetime(file_path).strftime(fmt)

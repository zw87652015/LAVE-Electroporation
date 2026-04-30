import os
import sys
import re
import tifffile
import numpy as np
import logging
from pathlib import Path
from natsort import natsorted
from typing import List, Tuple, Optional, Dict
from datetime import datetime

# Import shooting_time utility from shared_utils
_shared_utils_path = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'shared_utils'))
if _shared_utils_path not in sys.path:
    sys.path.insert(0, _shared_utils_path)
from shooting_time import get_best_shooting_datetime

logger = logging.getLogger(__name__)

class ImageLoader:
    def __init__(self):
        self.file_paths: List[str] = []
        self.timestamps: Dict[int, datetime] = {}  # frame_idx -> datetime
        self.arw_folder: Optional[str] = None  # Separate folder for ARW files
        self._arw_index: Dict[str, str] = {}  # lower(stem) -> full path
        self._timestamp_sources: Dict[int, Dict[str, str]] = {}  # idx -> {source,path}
        self.image_shape: Optional[Tuple[int, int]] = None
        self.dtype: Optional[np.dtype] = None
        self.images: Dict[int, np.ndarray] = {}  # Cache for loaded images
        
    def load_directory(self, directory: str, arw_folder: Optional[str] = None) -> Tuple[int, str]:
        """
        Scan directory for TIFF files and validate them.
        Args:
            directory: Directory containing TIFF files
            arw_folder: Optional separate directory containing ARW files for timestamp extraction
        Returns: (count, message)
        """
        self.file_paths = []
        self.timestamps = {}
        self.arw_folder = arw_folder
        self._arw_index = {}
        self._timestamp_sources = {}
        self.images = {}
        self.image_shape = None
        self.dtype = None
        
        path = Path(directory)
        if not path.exists() or not path.is_dir():
            return 0, "Directory does not exist."
            
        # Find all TIFF files (use set to avoid duplicates on case-insensitive filesystems)
        extensions = ['*.tif', '*.tiff', '*.TIF', '*.TIFF']
        files = set()
        for ext in extensions:
            files.update(path.glob(ext))
            
        if not files:
            return 0, "No TIFF files found in directory."
            
        # Sort files naturally
        self.file_paths = natsorted([str(f) for f in files])

        # Build ARW index (optional, recursive, case-insensitive)
        if self.arw_folder and os.path.isdir(self.arw_folder):
            self._build_arw_index(self.arw_folder)
            logger.debug(f"ARW index built: {len(self._arw_index)} files under '{self.arw_folder}'")
        else:
            if self.arw_folder:
                logger.debug(f"ARW folder set but not a directory: '{self.arw_folder}'")
            else:
                logger.debug("ARW folder not set; ARW matching disabled")

        # Validate first image to get properties
        try:
            first_img = tifffile.imread(self.file_paths[0])
            self.image_shape = first_img.shape
            self.dtype = first_img.dtype
        except Exception as e:
            self.file_paths = []
            return 0, f"Failed to load first image: {str(e)}"
            
        # Validate all images have same dimensions (lazy check or full check?)
        # For performance, we'll check dimensions as we load, or maybe check first few.
        # But for robust batch processing, we might want to ensure consistency now.
        # Let's verify dimensions of all files - it might take a moment but saves pain later.
        # To avoid blocking UI for too long on HUGE datasets, we could do this in a thread or
        # just trust files are consistent and handle errors during processing.
        # For now, let's assume consistency based on first file and check during access.
        
        return len(self.file_paths), f"Found {len(self.file_paths)} images. Shape: {self.image_shape}, Type: {self.dtype}"

    def get_frame(self, index: int) -> Optional[np.ndarray]:
        """
        Load a specific frame by index.
        """
        if index < 0 or index >= len(self.file_paths):
            return None
            
        if index in self.images:
            return self.images[index]
            
        try:
            # Check if using memmap is beneficial?
            # For individual 2D files, direct read is usually fine.
            img = tifffile.imread(self.file_paths[index])
            
            # Validation
            if img.shape != self.image_shape:
                raise ValueError(f"Image dimension mismatch at index {index}. Expected {self.image_shape}, got {img.shape}")
                
            # Cache strategy - simple LRU or just keep current? 
            # For now, let's not cache everything to avoid OOM.
            # Just return the image. If we want caching, we can add a small LRU cache.
            return img
        except Exception as e:
            print(f"Error loading frame {index}: {e}")
            return None

    def get_filename(self, index: int) -> str:
        if 0 <= index < len(self.file_paths):
            return os.path.basename(self.file_paths[index])
        return ""
        
    def get_total_frames(self) -> int:
        return len(self.file_paths)
    
    def clear_timestamp_cache(self):
        """Clear cached timestamps to force re-extraction (e.g., after ARW folder change)."""
        self.timestamps.clear()
        self._timestamp_sources.clear()
        logger.debug("Timestamp cache cleared")
    
    def extract_all_timestamps(self):
        """
        Extract timestamps for ALL frames at once from ARW files using batch exiftool.
        Only call this when ARW folder is set - skips if no ARW folder.
        """
        if not self.file_paths:
            logger.warning("No files loaded, cannot extract timestamps")
            return
        
        if not self.arw_folder or not self._arw_index:
            logger.debug("No ARW folder/index set, skipping timestamp extraction")
            return
        
        self.timestamps.clear()
        self._timestamp_sources.clear()
        
        # Build mapping: tiff_index -> arw_path
        arw_paths_map: Dict[int, str] = {}
        for index, tiff_path in enumerate(self.file_paths):
            arw_path = self._find_arw_file(tiff_path)
            if arw_path:
                arw_paths_map[index] = arw_path
        
        if not arw_paths_map:
            logger.warning("No ARW files matched any TIFF files")
            return
        
        logger.info(f"Extracting timestamps from {len(arw_paths_map)} ARW files (batch exiftool)...")
        
        # Batch exiftool call - extract DateTimeOriginal for all ARW files at once
        arw_list = list(arw_paths_map.values())
        timestamps_by_path = self._batch_exiftool_timestamps(arw_list)
        
        # Map back to frame indices
        for index, arw_path in arw_paths_map.items():
            norm_path = os.path.normpath(arw_path)
            ts = timestamps_by_path.get(norm_path)
            if ts:
                self.timestamps[index] = ts
                self._timestamp_sources[index] = {'source': 'arw', 'path': arw_path}
        
        logger.info(f"Timestamp extraction complete: {len(self.timestamps)}/{len(self.file_paths)} frames have ARW timestamps")
    
    def _batch_exiftool_timestamps(self, arw_paths: List[str]) -> Dict[str, datetime]:
        """
        Call exiftool once for all ARW files and return dict of path -> datetime.
        Much faster than calling exiftool per-file.
        """
        import subprocess
        
        if not arw_paths:
            return {}
        
        try:
            # exiftool -s -s -s -DateTimeOriginal -d "%Y-%m-%d %H:%M:%S" file1 file2 ...
            # With -json for structured output
            cmd = [
                "exiftool",
                "-json",
                "-DateTimeOriginal",
                "-d", "%Y-%m-%d %H:%M:%S",
            ] + arw_paths
            
            # Use UTF-8 encoding for subprocess to handle Chinese characters in paths
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', check=False)
            
            if result.returncode != 0:
                logger.warning(f"exiftool batch failed: {result.stderr}")
                return {}
            
            import json
            try:
                data = json.loads(result.stdout)
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse exiftool JSON output: {e}")
                logger.debug(f"exiftool stdout: {result.stdout[:500]}")
                return {}
            
            timestamps: Dict[str, datetime] = {}
            # Build a mapping from filename (basename) to datetime for robust matching
            filename_to_dt: Dict[str, datetime] = {}
            
            for item in data:
                src_file = item.get("SourceFile", "")
                dt_str = item.get("DateTimeOriginal", "")
                logger.debug(f"exiftool result: file={src_file}, DateTimeOriginal={dt_str}")
                if src_file and dt_str:
                    try:
                        dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
                        # Use basename for matching to avoid path encoding issues
                        basename = os.path.basename(src_file)
                        filename_to_dt[basename.lower()] = dt
                        logger.debug(f"Parsed timestamp: {basename} -> {dt}")
                    except ValueError as e:
                        logger.warning(f"Failed to parse timestamp '{dt_str}' for {src_file}: {e}")
                else:
                    logger.debug(f"Missing data: src_file={bool(src_file)}, dt_str={bool(dt_str)}")
            
            # Now map back to original full paths using basename matching
            for arw_path in arw_paths:
                basename = os.path.basename(arw_path).lower()
                if basename in filename_to_dt:
                    timestamps[os.path.normpath(arw_path)] = filename_to_dt[basename]
                    logger.debug(f"Mapped {arw_path} -> {filename_to_dt[basename]}")
            
            logger.debug(f"Extracted {len(timestamps)} timestamps from {len(data)} ARW files")
            return timestamps
            
        except FileNotFoundError:
            logger.error("exiftool not found in PATH")
            return {}
        except Exception as e:
            logger.exception(f"Batch exiftool error: {e}")
            return {}

    def _build_arw_index(self, root_folder: str) -> None:
        """Index all .ARW files under root_folder (recursive) for fast matching."""
        try:
            count = 0
            for dirpath, _, filenames in os.walk(root_folder):
                for fn in filenames:
                    if fn.lower().endswith('.arw'):
                        stem = os.path.splitext(fn)[0].lower()
                        full_path = os.path.join(dirpath, fn)
                        # Keep the first occurrence; don't overwrite deterministically
                        if stem not in self._arw_index:
                            self._arw_index[stem] = full_path
                            count += 1
            logger.debug(f"Indexed {count} ARW files (unique stems={len(self._arw_index)})")
        except Exception:
            # If indexing fails, fall back to direct name probing
            self._arw_index = {}
            logger.exception("Failed to build ARW index; falling back to direct probing")

    def _candidate_arw_stems(self, tiff_stem: str) -> List[str]:
        """Generate candidate ARW stems from a TIFF stem in a conservative way."""
        stems: List[str] = []

        def add(s: str):
            s = (s or '').strip()
            if s and s not in stems:
                stems.append(s)

        add(tiff_stem)

        # Common intensity-map suffixes: remove only known tail markers (do NOT split at first underscore)
        known_suffixes = [
            '_roi',
            '_RAWcomposite',
            '_rawcomposite',
            '_intensity',
            '_Intensity',
        ]

        for suf in known_suffixes:
            if tiff_stem.endswith(suf):
                add(tiff_stem[:-len(suf)])

        # If we still have suffix chunks, try stripping only the *last* chunk iteratively
        # Example: IMG_0123_roi_frame0001 -> IMG_0123_roi -> IMG_0123
        tmp = tiff_stem
        for _ in range(4):
            if '_' in tmp:
                tmp = tmp.rsplit('_', 1)[0]
                add(tmp)
            else:
                break

        tmp = tiff_stem
        for _ in range(2):
            if '-' in tmp:
                tmp = tmp.rsplit('-', 1)[0]
                add(tmp)
            else:
                break

        return stems
        
    def _find_arw_file(self, tiff_path: str) -> Optional[str]:
        """
        Find corresponding ARW file for a TIFF file.
        Searches in ARW folder if specified, otherwise in TIFF directory.
        """
        tiff_stem = os.path.splitext(os.path.basename(tiff_path))[0]
        candidates = [s.lower() for s in self._candidate_arw_stems(tiff_stem)]

        logger.debug(f"ARW match start: tiff='{os.path.basename(tiff_path)}' stem='{tiff_stem}'")
        logger.debug(f"ARW candidates (stems): {candidates}")

        # 1) Fast path: index lookup in ARW folder
        if self._arw_index:
            for stem in candidates:
                if stem in self._arw_index:
                    logger.debug(f"ARW index hit: stem='{stem}' -> '{self._arw_index[stem]}'")
                    return self._arw_index[stem]
            logger.debug("ARW index miss for all candidates")
        else:
            logger.debug("ARW index empty (no ARWs indexed)")

        # 2) Direct probing in ARW folder + TIFF folder
        search_dirs: List[str] = []
        if self.arw_folder:
            search_dirs.append(self.arw_folder)
        search_dirs.append(os.path.dirname(tiff_path))

        for search_dir in search_dirs:
            for stem in candidates:
                for ext in ('.ARW', '.arw'):
                    candidate_path = os.path.join(search_dir, stem + ext)
                    if os.path.exists(candidate_path):
                        logger.debug(f"ARW direct hit: '{candidate_path}'")
                        return candidate_path

        logger.debug("ARW direct probing miss; trying closest-by-mtime fallback")

        # 3) Last resort: find closest ARW by modification time
        return self._find_closest_arw_by_time(tiff_path)
        
    def _find_closest_arw_by_time(self, tiff_path: str) -> Optional[str]:
        """
        Find ARW file with closest modification time to TIFF file.
        Searches in ARW folder if specified, otherwise in TIFF directory.
        """
        try:
            tiff_mtime = os.path.getmtime(tiff_path)
            
            # Determine search directory
            search_dir = self.arw_folder if self.arw_folder else os.path.dirname(tiff_path)
            
            # Find all ARW files in directory
            arw_files = []
            for filename in os.listdir(search_dir):
                if filename.lower().endswith('.arw'):
                    arw_path = os.path.join(search_dir, filename)
                    arw_mtime = os.path.getmtime(arw_path)
                    time_diff = abs(arw_mtime - tiff_mtime)
                    arw_files.append((arw_path, time_diff))
            
            if not arw_files:
                return None
            
            # Find closest match
            closest_arw = min(arw_files, key=lambda x: x[1])
            
            # Only accept if time difference is less than 1 hour
            if closest_arw[1] < 3600:
                logger.debug(f"ARW closest-by-mtime hit: '{closest_arw[0]}' (|dt|={closest_arw[1]:.3f}s)")
                return closest_arw[0]
            else:
                logger.debug(f"ARW closest-by-mtime rejected (|dt|={closest_arw[1]:.3f}s >= 3600s)")
                return None
                
        except Exception:
            logger.exception("ARW closest-by-mtime failed")
            return None
            
    def _get_timestamp(self, index: int) -> datetime:
        """
        Get timestamp for a single file. Returns cached value if available.
        Returns None if no ARW timestamp was extracted for this frame.
        """
        if index in self.timestamps:
            return self.timestamps[index]
        # No timestamp available (ARW not found or not extracted)
        return None

    def get_timestamp_info(self, index: int) -> Tuple[Optional[datetime], str, str]:
        """Return (timestamp, source, path). source in {'arw','tif','mtime','none'}."""
        ts = self._get_timestamp(index)
        info = self._timestamp_sources.get(index)
        if ts is None or info is None:
            return ts, 'none', ''
        return ts, info.get('source', 'none'), info.get('path', '')
                
    def get_timestamp(self, index: int) -> Optional[datetime]:
        """
        Get timestamp for a specific frame.
        """
        return self._get_timestamp(index)
        
    def get_elapsed_time(self, index: int) -> Optional[float]:
        """
        Get elapsed time in seconds from first frame.
        """
        t0 = self._get_timestamp(0)
        t1 = self._get_timestamp(index)
        if t0 is None or t1 is None:
            return None
        return (t1 - t0).total_seconds()

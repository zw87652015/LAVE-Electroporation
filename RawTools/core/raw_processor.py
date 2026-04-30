"""
Raw Processor Module for Sony ARW Files
Handles extraction of untouched Bayer data and export to 16-bit TIFF
"""

import os
import numpy as np
import rawpy
import tifffile
from typing import Tuple, Optional, List
import logging
import concurrent.futures

from core.shooting_time import get_best_shooting_datetime

class RawProcessor:
    """Processes Sony ARW files to extract raw Bayer data"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.max_threads = self._detect_optimal_threads()
    
    def _detect_optimal_threads(self) -> int:
        """
        Detect optimal number of threads for batch processing
        
        Returns:
            Optimal thread count (half of CPU cores for stability)
        """
        cpu_count = os.cpu_count() or 1
        
        # For academic consistency, use half of CPU cores
        # This prevents potential timing/caching differences in raw decoding
        optimal_threads = max(1, cpu_count // 2)
        
        self.logger.info(f"Detected {cpu_count} CPU cores, using {optimal_threads} threads")
        return optimal_threads
    
    def process_arw_file_parallel(self, arw_files: List[str], output_dir: str, 
                                 progress_callback=None, file_processed_callback=None,
                                 for_viewing: bool = False) -> List[str]:
        """
        Process multiple ARW files in parallel using ThreadPoolExecutor
        
        Args:
            arw_files: List of ARW file paths
            output_dir: Directory to save TIFF outputs
            progress_callback: Optional callback for progress updates
            file_processed_callback: Optional callback for individual file completion
            for_viewing: If True, scale for human viewing; False for measurement
            
        Returns:
            List of successfully processed output file paths
        """
        processed_files = []
        
        def process_single_file(arw_path):
            """Process single file for parallel execution"""
            import threading
            thread_id = threading.current_thread().name
            filename = os.path.basename(arw_path)
            
            try:
                self.logger.info(f"[Thread-{thread_id}] Processing {filename}")
                result = self.process_arw_file(arw_path, output_dir, for_viewing=for_viewing)
                if file_processed_callback:
                    file_processed_callback(filename, "Success")
                return result
            except Exception as e:
                error_msg = f"Failed to process {filename}: {str(e)}"
                self.logger.error(f"[Thread-{thread_id}] {error_msg}")
                if file_processed_callback:
                    file_processed_callback(filename, f"Error: {str(e)}")
                return None
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            # Submit all tasks
            future_to_file = {executor.submit(process_single_file, arw_path): arw_path 
                            for arw_path in arw_files}
            
            # Process completed tasks
            for i, future in enumerate(concurrent.futures.as_completed(future_to_file)):
                result = future.result()
                if result:
                    processed_files.append(result)
                
                # Update progress if callback provided
                if progress_callback:
                    progress_callback(i + 1, len(arw_files))
        
        return processed_files
    
    def extract_raw_bayer_data(self, arw_path: str) -> Tuple[np.ndarray, dict]:
        """
        Extract raw Bayer data from Sony ARW file without processing
        
        Args:
            arw_path: Path to ARW file
            
        Returns:
            Tuple of (raw_bayer_array, metadata_dict)
        """
        try:
            with rawpy.imread(arw_path) as raw:
                # Get raw Bayer data (16-bit)
                raw_image = raw.raw_image.copy()
                
                # Extract basic metadata - only what we can reliably access
                metadata = {
                    'width': raw.sizes.width,
                    'height': raw.sizes.height,
                    'raw_width': raw.sizes.raw_width,
                    'raw_height': raw.sizes.raw_height,
                    'black_level': getattr(raw, 'black_level_per_channel', None),
                    'white_level': getattr(raw, 'white_level', None),
                    'color_desc': getattr(raw, 'color_desc', None),
                    'raw_type': getattr(raw, 'raw_type', None),
                    'pattern': getattr(raw, 'raw_pattern', None),
                    'camera_make': 'Sony',  # Default for ARW files
                    'camera_model': 'Unknown',
                    'iso': None,
                    'exposure_time': None,
                    'aperture': None,
                    'focal_length': None
                }
                
                return raw_image, metadata
                
        except Exception as e:
            self.logger.error(f"Error extracting raw data from {arw_path}: {str(e)}")
            raise
    
    def autoscale_to_16bit(self, raw_data: np.ndarray, metadata: dict, 
                            for_viewing: bool = False) -> np.ndarray:
        """
        Process raw data to 16-bit format
        
        Args:
            raw_data: Raw Bayer data array
            metadata: Raw file metadata
            for_viewing: If True, stretch to full 16-bit range for human viewing;
                        If False, preserve original values for intensity measurement
            
        Returns:
            16-bit array
        """
        if for_viewing:
            # Stretch to full 16-bit range for human viewing
            # This makes the image visible in standard image viewers
            data = raw_data.astype(np.float64)
            data_min = data.min()
            data_max = data.max()
            
            if data_max > data_min:
                # Normalize to 0-1, then scale to 16-bit range
                normalized = (data - data_min) / (data_max - data_min)
                scaled = (normalized * 65535).astype(np.uint16)
            else:
                # Constant image - just return zeros
                scaled = np.zeros_like(raw_data, dtype=np.uint16)
            
            return scaled
        else:
            # Preserve original raw values without any scaling
            # This maintains absolute sensor readout values for academic analysis
            return raw_data.astype(np.uint16)
    
    def export_as_tiff(self, raw_data: np.ndarray, metadata: dict, 
                      output_path: str, arw_path: str) -> None:
        """
        Export raw Bayer data as uncompressed 16-bit TIFF with EXIF
        
        Args:
            raw_data: Processed raw Bayer data
            metadata: Raw file metadata
            output_path: Output TIFF file path
            arw_path: Original ARW file path for EXIF extraction
        """
        try:
            # Ensure data is 16-bit
            if raw_data.dtype != np.uint16:
                raw_data = raw_data.astype(np.uint16)
            
            # Create TIFF with basic metadata
            file_dt = get_best_shooting_datetime(arw_path)
            tifffile.imwrite(
                output_path,
                raw_data,
                dtype=np.uint16,
                compression=None,  # Uncompressed
                metadata={
                    'make': metadata.get('camera_make', ''),
                    'model': metadata.get('camera_model', ''),
                    'software': 'RawTools Academic Export',
                    'documentname': os.path.basename(arw_path),
                    'datetime': file_dt.strftime('%Y:%m:%d %H:%M:%S')
                }
            )
            
            # Add EXIF data if available
            self._copy_exif_data(arw_path, output_path)
            
        except Exception as e:
            self.logger.error(f"Error exporting TIFF to {output_path}: {str(e)}")
            raise
    
    def _copy_exif_data(self, source_path: str, target_path: str) -> None:
        """
        Copy EXIF data from ARW to TIFF using Python libraries
        
        Args:
            source_path: Source ARW file
            target_path: Target TIFF file
        """
        try:
            # Normalize paths to fix Windows path issues
            source_path = os.path.normpath(source_path)
            target_path = os.path.normpath(target_path)
            
            # Skip EXIF processing for paths with non-ASCII characters
            # PIL/piexif have issues with non-ASCII paths on Windows
            try:
                # Check if path contains non-ASCII characters
                source_path.encode('ascii')
                target_path.encode('ascii')
            except UnicodeEncodeError:
                self.logger.info("Skipping EXIF processing for file with non-ASCII characters in path")
                return
            
            # Try using piexif for EXIF handling
            import piexif
            from PIL import Image
            
            # Extract EXIF from original file if possible
            try:
                # Try to load ARW as image (may not work for all formats)
                with Image.open(source_path) as img:
                    if hasattr(img, '_getexif') and img._getexif() is not None:
                        exif_dict = piexif.load(img.info.get('exif', b''))
                        
                        # Add EXIF to TIFF
                        with Image.open(target_path) as tiff_img:
                            tiff_img.save(target_path, exif=piexif.dump(exif_dict))
                            self.logger.info("EXIF data copied successfully")
                            return
            except Exception:
                # If direct extraction fails, try to get EXIF from rawpy metadata
                pass
            
            # Fallback: Create basic EXIF from rawpy metadata
            self._create_basic_exif_from_metadata(source_path, target_path)
                
        except ImportError:
            # piexif not available - continue without EXIF
            self.logger.info("EXIF libraries not available - continuing without EXIF")
        except Exception as e:
            # Silently continue without EXIF - not critical for academic use
            self.logger.debug(f"EXIF processing skipped: {str(e)}")
    
    def _create_basic_exif_from_metadata(self, source_path: str, target_path: str) -> None:
        """Create basic EXIF from file info"""
        try:
            from PIL import Image
            import piexif
            
            # Normalize paths to fix Windows path issues
            source_path = os.path.normpath(source_path)
            target_path = os.path.normpath(target_path)
            
            file_time = get_best_shooting_datetime(source_path)
            
            # Create basic EXIF dictionary
            exif_dict = {
                "0th": {
                    piexif.ImageIFD.Make: 'Sony',
                    piexif.ImageIFD.Model: 'ARW Camera',
                    piexif.ImageIFD.Software: 'RawTools Academic Export',
                    piexif.ImageIFD.DateTime: file_time.strftime('%Y:%m:%d %H:%M:%S'),
                },
                "Exif": {
                    piexif.ExifIFD.DateTimeOriginal: file_time.strftime('%Y:%m:%d %H:%M:%S'),
                    piexif.ExifIFD.DateTimeDigitized: file_time.strftime('%Y:%m:%d %H:%M:%S'),
                }
            }
            
            # Add EXIF to TIFF
            with Image.open(target_path) as tiff_img:
                tiff_img.save(target_path, exif=piexif.dump(exif_dict))
                self.logger.info("Basic EXIF data created from file info")
                
        except Exception as e:
            self.logger.warning(f"Failed to create basic EXIF: {str(e)}")
    
    def process_arw_file(self, arw_path: str, output_dir: str, 
                         for_viewing: bool = False) -> str:
        """
        Complete processing pipeline for a single ARW file
        
        Args:
            arw_path: Path to ARW file
            output_dir: Directory to save TIFF output
            for_viewing: If True, scale for human viewing; False for measurement
            
        Returns:
            Path to created TIFF file
        """
        # Extract raw Bayer data
        raw_data, metadata = self.extract_raw_bayer_data(arw_path)
        
        # Process to 16-bit
        scaled_data = self.autoscale_to_16bit(raw_data, metadata, for_viewing=for_viewing)
        
        # Generate output filename
        base_name = os.path.splitext(os.path.basename(arw_path))[0]
        suffix = "_RAWview" if for_viewing else "_RAWcomposite"
        output_path = os.path.join(output_dir, f"{base_name}{suffix}.tif")
        # Normalize path immediately to fix Windows mixed slash issues
        output_path = os.path.normpath(output_path)
        
        # Export as TIFF
        self.export_as_tiff(scaled_data, metadata, output_path, arw_path)
        
        return output_path

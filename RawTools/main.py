#!/usr/bin/env python3
"""
RawTools - Sony ARW Batch Export Tool
Academic tool for extracting untouched Bayer data from Sony .arw files
Exports uncompressed 16-bit TIFF with EXIF preservation
"""

import sys
import os
from PyQt6.QtWidgets import QApplication
from ui.main_window import MainWindow

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("RawTools")
    app.setApplicationVersion("1.2")
    app.setOrganizationName("Academic Light Measurement Tools")
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()

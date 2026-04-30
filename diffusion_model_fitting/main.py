"""
Entry point for the Diffusion Model Fitting application.
"""

import sys
import os

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main_window import main

if __name__ == '__main__':
    main()

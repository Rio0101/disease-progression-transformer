#!/usr/bin/env python3
"""Thin wrapper: generates synthetic EHR data via data/synthetic/generate_ehr.py."""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

if __name__ == "__main__":
    from data.synthetic.generate_ehr import main
    main()

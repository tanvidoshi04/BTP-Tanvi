#!/usr/bin/env python3
import os
import runpy

if __name__ == "__main__":
    runpy.run_path(
        os.path.join(os.path.dirname(__file__), "scripts", "tests", "smoke_test_biaffine_collate.py"),
        run_name="__main__",
    )

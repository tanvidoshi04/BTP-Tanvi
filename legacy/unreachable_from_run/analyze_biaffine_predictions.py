#!/usr/bin/env python
import os
import runpy

if __name__ == "__main__":
    runpy.run_path(
        os.path.join(os.path.dirname(__file__), "scripts", "analysis", "analyze_biaffine_predictions.py"),
        run_name="__main__",
    )

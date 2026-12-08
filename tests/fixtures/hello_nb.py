# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% tags=["parameters"]
name = "x"
out = "."
run_dir = ""

# %%
import warnings
from pathlib import Path

from kit.runs import note

Path(out, f"{name}.txt").write_text("hi")
print("hello-output")
warnings.warn("noisy-library-warning", FutureWarning)
note(run_dir, "key-line: hello")

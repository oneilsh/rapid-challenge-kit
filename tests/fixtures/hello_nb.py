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

# %%
from pathlib import Path

Path(out, f"{name}.txt").write_text("hi")
print("hello-output")

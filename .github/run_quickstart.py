# Copyright (C) 2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Run the README quickstart against the installed package. Call it from outside the repository."""

import re
from pathlib import Path

from PIL import Image

if __name__ == "__main__":
    readme = Path(__file__).parents[1].joinpath("README.md").read_text(encoding="utf-8")
    code = re.search(r"quickstart-example-start -->\s*```python\n(.*?)\n```", readme, re.DOTALL)[1]
    Image.new("RGB", (320, 240)).save("my_photo.jpg")
    exec(compile(code, "README.md", "exec"))  # noqa: S102

"""Private inputs and generated outputs live outside the source checkout."""

import os
from pathlib import Path


PRIVATE_ROOT = Path(os.environ.get('TILT_PRIVATE_ROOT') or Path.home() / '.local/share/tilt').expanduser().resolve()
BATCH_ROOT = PRIVATE_ROOT / 'batches'
OUTPUT_ROOT = PRIVATE_ROOT / 'outputs'
QUESTION_FILE = PRIVATE_ROOT / 'inputs' / 'prism_queries_300.json'

"""Does one geometry.cut_job in a Blender process of its own:

    blender --background --factory-startup --python cut_worker.py -- FOLDER

FOLDER holds job.pickle. The result goes to result.pickle, and how far along
it is (0 to 1) to progress.txt. Started by operators.cutting, never imported.
"""

import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(folder):
    from geometry import cut_job

    def progress(fraction):
        try:
            (folder / "progress.new").write_text(f"{fraction:.3f}")
            os.replace(folder / "progress.new", folder / "progress.txt")
        except OSError:
            pass  # on Windows, while it's being read

    job = pickle.loads((folder / "job.pickle").read_bytes())
    result = cut_job.run(job, progress)
    (folder / "result.new").write_bytes(pickle.dumps(result))
    os.replace(folder / "result.new", folder / "result.pickle")


main(Path(sys.argv[-1]))

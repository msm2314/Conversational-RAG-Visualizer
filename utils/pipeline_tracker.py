from contextlib import contextmanager
from time import perf_counter


class PipelineTracker:

    def __init__(self):
        self.steps = []

    @contextmanager
    def stage(self, name, inputs=None):

        step = {
            "name": name,
            "status": "Running",
            "inputs": inputs or {},
            "outputs": {},
            "duration_ms": 0,
            "error": None
        }

        self.steps.append(step)

        start = perf_counter()

        try:
            yield step["outputs"]

            step["status"] = "Completed"

        except Exception as error:

            step["status"] = "Failed"
            step["error"] = str(error)

            raise

        finally:

            step["duration_ms"] = round(
                (perf_counter() - start) * 1000,
                2
            )

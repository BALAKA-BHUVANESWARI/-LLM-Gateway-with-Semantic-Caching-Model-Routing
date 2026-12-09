"""An application that cannot start, for the launcher's crash-loop test (tests/unit/test_serve.py): importing it fails."""
raise RuntimeError("this worker cannot start")

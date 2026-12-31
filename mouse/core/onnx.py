"""ONNX Runtime, which runs the models, with its usage reports switched off. Always take it from here.

From version 1.29 on, the official ONNX Runtime sends usage reports to Microsoft over the internet unless it is told
not to. Mouse uses the last version without that part. Older ones can still hand events to Windows itself, which is
switched off here. The word in the environment is a second lock, in case somebody installs a newer version.
"""

import os

os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # must come first: the library looks at it only while it is loading

import onnxruntime  # noqa: E402

onnxruntime.disable_telemetry_events()

__all__ = ["onnxruntime"]

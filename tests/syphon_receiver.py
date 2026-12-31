"""Stands in for OBS on the Mac: another program that receives "Mouse" through Syphon.

    python tests/syphon_receiver.py SECONDS RESULT.npz

It blends the way OBS's own Syphon Client source does (ordinary transparency), over a moving picture.
"""

import sys
import time

import numpy as np
import syphon
from Foundation import NSDate, NSRunLoop
from syphon.utils.numpy import copy_mtl_texture_to_image


def main(seconds: float, target: str) -> None:
    client, found, arrived, last = None, None, [], None
    end = time.monotonic() + seconds + 6
    directory = syphon.SyphonServerDirectory()
    while time.monotonic() < end:
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.0005 if client else 0.05))
        if client is None:
            found = next((s for s in directory.servers if s.name == "Mouse"), None)
            if found is not None:
                client = syphon.SyphonMetalClient(found)
                end = time.monotonic() + seconds
        elif client.has_new_frame:
            image = client.new_frame_image
            now = time.monotonic()
            last = copy_mtl_texture_to_image(image)[..., [2, 1, 0, 3]]  # Syphon keeps blue first
            arrived.append((int(last[0, 0, 0]) + 256 * int(last[0, 0, 1]), now))
    if last is None:
        sys.exit("nothing came")
    np.savez(target, arrived=np.array(arrived), last=last, app=found.app_name)


if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2])

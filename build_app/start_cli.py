"""Where the packaged mouse-cli.exe starts."""

import sys

from mouse.cutout.service import WORKER_FLAG

if sys.argv[1:2] == [WORKER_FLAG]:
    from mouse.cutout.worker import main

    sys.exit(main(sys.argv[2:]))

from mouse.cli import main

sys.exit(main())

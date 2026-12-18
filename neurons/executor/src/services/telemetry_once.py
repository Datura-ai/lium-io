"""One operator request replaces this CLI process with the native sender."""

import os

LIUMD = "/usr/local/bin/liumd"


if __name__ == "__main__":
    os.execv(LIUMD, [LIUMD, "telemetry", "send"])

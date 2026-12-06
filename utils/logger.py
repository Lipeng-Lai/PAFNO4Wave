import sys


class Logger:
    """Write stdout/stderr to both the terminal and a log file.

    This version is safer for HPC shared filesystems:
    1. It does not force flush on every write.
    2. If log-file I/O fails, training will not crash.
    3. Terminal output is still preserved when possible.
    """

    def __init__(self, filename: str, stream=sys.stdout):
        self.terminal = stream
        self.log = None
        self.log_failed = False

        try:
            # line buffering: flushes when a newline is written, but avoids excessive forced flush
            self.log = open(filename, "a", encoding="utf-8", buffering=1)
        except OSError as e:
            self.log_failed = True
            try:
                self.terminal.write(
                    f"\n[Logger warning] Failed to open log file: {filename}\n"
                )
                self.terminal.write(f"[Logger warning] OSError: {repr(e)}\n")
            except Exception:
                pass

    def write(self, message: str):
        # Write to terminal first
        try:
            self.terminal.write(message)
        except Exception:
            pass

        # Write to log file, but never let logging crash training
        if self.log is not None and not self.log_failed:
            try:
                self.log.write(message)
            except OSError as e:
                self.log_failed = True
                try:
                    self.terminal.write(
                        f"\n[Logger warning] Log file write failed. "
                        f"Disable file logging for this run. OSError: {repr(e)}\n"
                    )
                except Exception:
                    pass

    def flush(self):
        try:
            self.terminal.flush()
        except Exception:
            pass

        if self.log is not None and not self.log_failed:
            try:
                self.log.flush()
            except OSError as e:
                self.log_failed = True
                try:
                    self.terminal.write(
                        f"\n[Logger warning] Log file flush failed. "
                        f"Disable file logging for this run. OSError: {repr(e)}\n"
                    )
                except Exception:
                    pass

    def close(self):
        if self.log is not None:
            try:
                self.log.close()
            except Exception:
                pass

    def __getattr__(self, attr):
        return getattr(self.terminal, attr)

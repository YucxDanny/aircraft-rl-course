"""Linux advisory lease: prevent independent jobs writing one run directory."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import os

@contextmanager
def output_lease(directory):
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    # Keep the inode after release. Unlinking a lock file allows two owners.
    with (root/'.run.lock').open('a+') as handle:
        try:fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Output is owned by another process: {root}') from error
        try:
            handle.seek(0);handle.truncate();handle.write(str(os.getpid()));handle.flush()
            yield
        finally:fcntl.flock(handle.fileno(),fcntl.LOCK_UN)

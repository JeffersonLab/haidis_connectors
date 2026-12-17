"""POSIX shared memory reader."""

import os
import sys
import time
import math
import mmap
import struct
from posix_ipc import (SharedMemory, Semaphore, ExistentialError, BusyError,
                       SEMAPHORE_TIMEOUT_SUPPORTED)
import numpy as np

# Upper bound on ndim accepted from a frame header (numpy's historical limit)
MAX_NDIM = 32
DOUBLE_SIZE = 8

# Linux exposes POSIX shared memory and named semaphores as files here.
DEV_SHM = "/dev/shm"


class ShmemReader:
    """Reader for POSIX shared memory produced by a C++ ShmemWriter."""

    def __init__(self, shmem_name: str, size: int, sem_name: str, sem_ack_name: str):
        self.shmem_name = shmem_name
        self.size = size
        self.sem_name = sem_name
        self.sem_ack_name = sem_ack_name
        self.shm = None
        self.mapfile = None
        self.sem = None
        self.sem_ack = None
        # Identity (inodes) of the objects this reader opened. ShmemWriter
        # unlinks and re-creates the semaphores on every start, which leaves a
        # reader attached earlier waiting on the old objects forever; comparing
        # identities detects that so the reader can re-attach.
        self._identity = None

    @staticmethod
    def _inode(path: str):
        try:
            return os.stat(path).st_ino
        except OSError:
            return None

    def _current_identity(self):
        """Inodes the names refer to now, or None where /dev/shm is unavailable."""
        if not os.path.isdir(DEV_SHM):
            return None
        return (
            self._inode(os.path.join(DEV_SHM, self.shmem_name.lstrip("/"))),
            self._inode(os.path.join(DEV_SHM, "sem." + self.sem_name.lstrip("/"))),
            self._inode(os.path.join(DEV_SHM, "sem." + self.sem_ack_name.lstrip("/"))),
        )

    def writer_recreated(self) -> bool:
        """True if a name no longer refers to the object this reader holds
        (the writer restarted and re-created it)."""
        if self._identity is None:
            return False
        return self._current_identity() != self._identity

    def reopen(self) -> bool:
        """Release the current handles and attach to the writer's objects."""
        self.cleanup()
        return self.initialize()

    def initialize(self) -> bool:
        """Initialize shared memory connection, retrying until the writer creates resources."""
        try:
            print(f"Waiting for shared memory '{self.shmem_name}' to be created by writer...")
            while True:
                try:
                    self.shm = SharedMemory(self.shmem_name)
                    break
                except ExistentialError:
                    time.sleep(0.5)

            self.mapfile = mmap.mmap(self.shm.fd, self.size)
            print(f"Shared memory opened: {self.shmem_name} ({self.size} bytes)")

            print("Waiting for semaphores...")
            while True:
                try:
                    self.sem = Semaphore(self.sem_name)
                    break
                except ExistentialError:
                    time.sleep(0.5)

            while True:
                try:
                    self.sem_ack = Semaphore(self.sem_ack_name)
                    break
                except ExistentialError:
                    time.sleep(0.5)

            print(f"Semaphores opened: {self.sem_name}, {self.sem_ack_name}")

            # Drain any stale data-ready signals left by a prior run or an
            # eager writer that posted before the reader was ready.  Each
            # drained signal must be matched with an ack so the writer can
            # proceed.
            drained = 0
            while True:
                try:
                    self.sem.acquire(timeout=0)
                    drained += 1
                    self.sem_ack.release()
                except BusyError:
                    break
            if drained > 0:
                print(
                    f"Drained {drained} stale signal(s) from {self.sem_name} (acks sent)",
                    file=sys.stderr,
                )

            self._identity = self._current_identity()

            return True
        except Exception as e:
            print(f"Failed to initialize: {e}", file=sys.stderr)
            return False

    def wait_for_data(self, timeout: float | None = None) -> bool:
        """Wait until the writer signals new data is ready.

        With timeout=None, block indefinitely and return True. Otherwise wait
        at most timeout seconds and return False if nothing arrived (where the
        platform lacks semaphore timeouts this blocks).
        """
        if self.sem is None:
            return False
        if timeout is None or not SEMAPHORE_TIMEOUT_SUPPORTED:
            self.sem.acquire()
            return True
        try:
            self.sem.acquire(timeout)
            return True
        except BusyError:
            return False

    def acknowledge_data(self):
        """Signal that the reader has finished consuming the data."""
        if self.sem_ack is not None:
            self.sem_ack.release()

    def receive(self, reopen_check_sec: float | None = None
                ) -> np.ndarray | tuple[np.ndarray, int] | None:
        """Wait for a frame, read it and acknowledge it.

        The acknowledgment is sent even when the frame is malformed or
        reading fails, so a bad frame never leaves the writer blocked.
        Returns the same values as read_data().

        With reopen_check_sec set, wait in steps of that many seconds and,
        while idle, re-attach if the writer re-created the shared memory or
        semaphores (it does so on every start), so the reader may be started
        before or after the writer and survives writer restarts.
        """
        if reopen_check_sec is None:
            self.wait_for_data()
        else:
            while not self.wait_for_data(timeout=reopen_check_sec):
                if self.writer_recreated():
                    print("Writer re-created shared memory/semaphores; re-attaching",
                          file=sys.stderr)
                    if not self.reopen():
                        raise RuntimeError("Failed to re-attach to shared memory")
        try:
            return self.read_data()
        finally:
            self.acknowledge_data()

    def read_data(self) -> np.ndarray | tuple[np.ndarray, int] | None:
        """Read data array from shared memory.

        Returns the array directly when data_id is 0 (default/unused),
        or (array, data_id) when the writer set a non-zero data_id.
        Returns None on error or when the frame header is malformed.

        The caller must still call acknowledge_data() when this returns
        None, otherwise the writer times out on every subsequent write.
        Prefer receive(), which does that unconditionally.
        """
        if self.mapfile is None:
            print("Shared memory not initialized", file=sys.stderr)
            return None

        try:
            self.mapfile.seek(0)

            data_size = struct.unpack('Q', self.mapfile.read(8))[0]
            if data_size == 0:
                return None

            data_id = struct.unpack('H', self.mapfile.read(2))[0]
            ndim = struct.unpack('I', self.mapfile.read(4))[0]

            # Validate the header before trusting it for any further reads
            if not 1 <= ndim <= MAX_NDIM:
                print(f"Malformed frame: ndim ({ndim}) must be in 1..{MAX_NDIM}",
                      file=sys.stderr)
                return None

            if data_size % DOUBLE_SIZE != 0:
                print(f"Malformed frame: data_size ({data_size}) is not a multiple "
                      f"of {DOUBLE_SIZE}", file=sys.stderr)
                return None

            header_size = 8 + 2 + 4 + ndim * 4
            if header_size + data_size > self.size:
                print(f"Malformed frame: header ({header_size}) + data_size ({data_size}) "
                      f"exceeds shared memory size ({self.size})", file=sys.stderr)
                return None

            dims = struct.unpack(f'{ndim}I', self.mapfile.read(ndim * 4))

            num_doubles = data_size // DOUBLE_SIZE
            if math.prod(dims) != num_doubles:
                print(f"Malformed frame: product of dims {dims} != number of doubles "
                      f"({num_doubles}, data_size={data_size})", file=sys.stderr)
                return None

            data_bytes = self.mapfile.read(data_size)
            data = np.frombuffer(data_bytes, dtype=np.float64, count=num_doubles)
            array = data.reshape(dims)
            return array if data_id == 0 else (array, data_id)
        except Exception as e:
            print(f"Error reading data: {e}", file=sys.stderr)
            return None

    def cleanup(self):
        """Release all shared memory resources."""
        if self.mapfile is not None:
            self.mapfile.close()
            self.mapfile = None

        if self.shm is not None:
            self.shm.close_fd()
            self.shm = None

        if self.sem is not None:
            self.sem.close()
            self.sem = None

        if self.sem_ack is not None:
            self.sem_ack.close()
            self.sem_ack = None

        self._identity = None

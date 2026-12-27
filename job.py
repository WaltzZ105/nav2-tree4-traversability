"""Use the same Linux job name in the data, training and evaluation workers."""
import ctypes
import sys


def name_job():
    if sys.platform.startswith("linux"):
        if ctypes.CDLL(None).prctl(15, b"robotwin", 0, 0, 0):
            raise OSError("Failed to name job")

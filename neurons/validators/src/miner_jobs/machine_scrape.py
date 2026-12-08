from ctypes import *
import sys
import os
import difflib
import glob
import http.client
import json
import re
import shutil
import socket
import subprocess
import threading
import time
import psutil
from functools import wraps
import hashlib
from base64 import b64encode
from cryptography.fernet import Fernet
import tempfile


nvmlLib = None
libLoadLock = threading.Lock()
_nvmlLib_refcount = 0

_nvmlReturn_t = c_uint
NVML_SUCCESS = 0
NVML_ERROR_UNINITIALIZED = 1
NVML_ERROR_INVALID_ARGUMENT = 2
NVML_ERROR_NOT_SUPPORTED = 3
NVML_ERROR_NO_PERMISSION = 4
NVML_ERROR_ALREADY_INITIALIZED = 5
NVML_ERROR_NOT_FOUND = 6
NVML_ERROR_INSUFFICIENT_SIZE = 7
NVML_ERROR_INSUFFICIENT_POWER = 8
NVML_ERROR_DRIVER_NOT_LOADED = 9
NVML_ERROR_TIMEOUT = 10
NVML_ERROR_IRQ_ISSUE = 11
NVML_ERROR_LIBRARY_NOT_FOUND = 12
NVML_ERROR_FUNCTION_NOT_FOUND = 13
NVML_ERROR_CORRUPTED_INFOROM = 14
NVML_ERROR_GPU_IS_LOST = 15
NVML_ERROR_RESET_REQUIRED = 16
NVML_ERROR_OPERATING_SYSTEM = 17
NVML_ERROR_LIB_RM_VERSION_MISMATCH = 18
NVML_ERROR_IN_USE = 19
NVML_ERROR_MEMORY = 20
NVML_ERROR_NO_DATA = 21
NVML_ERROR_VGPU_ECC_NOT_SUPPORTED = 22
NVML_ERROR_INSUFFICIENT_RESOURCES = 23
NVML_ERROR_FREQ_NOT_SUPPORTED = 24
NVML_ERROR_ARGUMENT_VERSION_MISMATCH = 25
NVML_ERROR_DEPRECATED = 26
NVML_ERROR_NOT_READY = 27
NVML_ERROR_GPU_NOT_FOUND = 28
NVML_ERROR_INVALID_STATE = 29
NVML_ERROR_UNKNOWN = 999

# buffer size
NVML_DEVICE_INFOROM_VERSION_BUFFER_SIZE = 16
NVML_DEVICE_UUID_BUFFER_SIZE = 80
NVML_DEVICE_UUID_V2_BUFFER_SIZE = 96
NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE = 80
NVML_SYSTEM_NVML_VERSION_BUFFER_SIZE = 80
NVML_DEVICE_NAME_BUFFER_SIZE = 64
NVML_DEVICE_NAME_V2_BUFFER_SIZE = 96
NVML_DEVICE_SERIAL_BUFFER_SIZE = 30
NVML_DEVICE_PART_NUMBER_BUFFER_SIZE = 80
NVML_DEVICE_GPU_PART_NUMBER_BUFFER_SIZE = 80
NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE = 32
NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE = 32
NVML_DEVICE_PCI_BUS_ID_BUFFER_V2_SIZE = 16
NVML_GRID_LICENSE_BUFFER_SIZE = 128
NVML_VGPU_NAME_BUFFER_SIZE = 64
NVML_GRID_LICENSE_FEATURE_MAX_COUNT = 3
NVML_VGPU_METADATA_OPAQUE_DATA_SIZE = sizeof(c_uint) + 256
NVML_VGPU_PGPU_METADATA_OPAQUE_DATA_SIZE = 256
NVML_DEVICE_GPU_FRU_PART_NUMBER_BUFFER_SIZE = 0x14

_nvmlClockType_t = c_uint
NVML_CLOCK_GRAPHICS = 0
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_CLOCK_VIDEO = 3
NVML_CLOCK_COUNT = 4

NVML_VALUE_NOT_AVAILABLE_ulonglong = c_ulonglong(-1)

_nvmlTemperatureSensors_t = c_uint
NVML_TEMPERATURE_GPU = 0


class struct_c_nvmlDevice_t(Structure):
    pass  # opaque handle


c_nvmlDevice_t = POINTER(struct_c_nvmlDevice_t)

COMMANDS = {
    "CHECK_SYSBOX_COMPATIBILITY": [
        "docker", "run", "--rm",
        "--runtime=sysbox-runc",
        "--gpus", "all",
        # the P2P matrix as a rental sees it under this runtime; `|| true` keeps the GPU verdict on `nvidia-smi`
        "daturaai/compute-subnet-executor:latest",
        "sh", "-c", "nvidia-smi && echo LIUM_RENTAL_P2P && (nvidia-smi topo -p2p r || true)",
    ],
    "CHECK_STORAGE_LIMIT_ABILITY": [
        "docker", "run", "--rm",
        "--storage-opt", "size=1g",
        "--gpus", "all",
        "daturaai/compute-subnet-executor:latest", "nvidia-smi"
    ],
}


class _PrintableStructure(Structure):
    """
    Abstract class that produces nicer __str__ output than ctypes.Structure.
    e.g. instead of:
      >>> print str(obj)
      <class_name object at 0x7fdf82fef9e0>
    this class will print
      class_name(field_name: formatted_value, field_name: formatted_value)

    _fmt_ dictionary of <str _field_ name> -> <str format>
    e.g. class that has _field_ 'hex_value', c_uint could be formatted with
      _fmt_ = {"hex_value" : "%08X"}
    to produce nicer output.
    Default formatting string for all fields can be set with key "<default>" like:
      _fmt_ = {"<default>" : "%d MHz"} # e.g all values are numbers in MHz.
    If not set it's assumed to be just "%s"

    Exact format of returned str from this class is subject to change in the future.
    """
    _fmt_ = {}

    def __str__(self):
        result = []
        for x in self._fields_:
            key = x[0]
            value = getattr(self, key)
            fmt = "%s"
            if key in self._fmt_:
                fmt = self._fmt_[key]
            elif "<default>" in self._fmt_:
                fmt = self._fmt_["<default>"]
            result.append(("%s: " + fmt) % (key, value))
        return self.__class__.__name__ + "(" + ", ".join(result) + ")"

    def __getattribute__(self, name):
        res = super(_PrintableStructure, self).__getattribute__(name)
        # need to convert bytes to unicode for python3 don't need to for python2
        # Python 2 strings are of both str and bytes
        # Python 3 strings are not of type bytes
        # ctypes should convert everything to the correct values otherwise
        if isinstance(res, bytes):
            if isinstance(res, str):
                return res
            return res.decode()
        return res

    def __setattr__(self, name, value):
        if isinstance(value, str):
            # encoding a python2 string returns the same value, since python2 strings are bytes already
            # bytes passed in python3 will be ignored.
            value = value.encode()
        super(_PrintableStructure, self).__setattr__(name, value)


class c_nvmlMemory_t(_PrintableStructure):
    _fields_ = [
        ('c_nvmlMemory_t_total', c_ulonglong),
        ('c_nvmlMemory_t_free', c_ulonglong),
        ('c_nvmlMemory_t_used', c_ulonglong),
    ]
    _fmt_ = {'<default>': "%d B"}


class c_nvmlMemory_v2_t(_PrintableStructure):
    _fields_ = [
        ('c_nvmlMemory_v2_t_version', c_uint),
        ('c_nvmlMemory_v2_t_total', c_ulonglong),
        ('c_nvmlMemory_v2_t_reserved', c_ulonglong),
        ('c_nvmlMemory_v2_t_free', c_ulonglong),
        ('c_nvmlMemory_v2_t_used', c_ulonglong),
    ]
    _fmt_ = {'<default>': "%d B"}


nvmlMemory_v2 = 0x02000028


class c_nvmlUtilization_t(_PrintableStructure):
    _fields_ = [
        ('c_nvmlUtilization_t_gpu', c_uint),
        ('c_nvmlUtilization_t_memory', c_uint),
    ]
    _fmt_ = {'<default>': "%d %%"}


## Error Checking ##
class NVMLError(Exception):
    _valClassMapping = dict()
    # List of currently known error codes
    _errcode_to_string = {
        NVML_ERROR_UNINITIALIZED:       "Uninitialized",
        NVML_ERROR_INVALID_ARGUMENT:    "Invalid Argument",
        NVML_ERROR_NOT_SUPPORTED:       "Not Supported",
        NVML_ERROR_NO_PERMISSION:       "Insufficient Permissions",
        NVML_ERROR_ALREADY_INITIALIZED: "Already Initialized",
        NVML_ERROR_NOT_FOUND:           "Not Found",
        NVML_ERROR_INSUFFICIENT_SIZE:   "Insufficient Size",
        NVML_ERROR_INSUFFICIENT_POWER:  "Insufficient External Power",
        NVML_ERROR_DRIVER_NOT_LOADED:   "Driver Not Loaded",
        NVML_ERROR_TIMEOUT:             "Timeout",
        NVML_ERROR_IRQ_ISSUE:           "Interrupt Request Issue",
        NVML_ERROR_LIBRARY_NOT_FOUND:   "NVML Shared Library Not Found",
        NVML_ERROR_FUNCTION_NOT_FOUND:  "Function Not Found",
        NVML_ERROR_CORRUPTED_INFOROM:   "Corrupted infoROM",
        NVML_ERROR_GPU_IS_LOST:         "GPU is lost",
        NVML_ERROR_RESET_REQUIRED:      "GPU requires restart",
        NVML_ERROR_OPERATING_SYSTEM:    "The operating system has blocked the request.",
        NVML_ERROR_LIB_RM_VERSION_MISMATCH: "RM has detected an NVML/RM version mismatch.",
        NVML_ERROR_MEMORY:              "Insufficient Memory",
        NVML_ERROR_UNKNOWN:             "Unknown Error",
    }

    def __new__(typ, value):
        '''
        Maps value to a proper subclass of NVMLError.
        See _extractNVMLErrorsAsClasses function for more details
        '''
        if typ == NVMLError:
            typ = NVMLError._valClassMapping.get(value, typ)
        obj = Exception.__new__(typ)
        obj.value = value
        return obj

    def __str__(self):
        try:
            if self.value not in NVMLError._errcode_to_string:
                NVMLError._errcode_to_string[self.value] = str(nvmlErrorString(self.value))
            return NVMLError._errcode_to_string[self.value]
        except NVMLError:
            return "NVML Error with code %d" % self.value

    def __eq__(self, other):
        return self.value == other.value


class c_nvmlProcessInfo_v2_t(_PrintableStructure):
    _fields_ = [
        ('c_nvmlProcessInfo_v2_t_pid', c_uint),
        ('c_nvmlProcessInfo_v2_t_usedGpuMemory', c_ulonglong),
        ('c_nvmlProcessInfo_v2_t_gpuInstanceId', c_uint),
        ('c_nvmlProcessInfo_v2_t_computeInstanceId', c_uint),
    ]
    _fmt_ = {'_fmt_usedGpuMemory': "%d B"}


c_nvmlProcessInfo_v3_t = c_nvmlProcessInfo_v2_t

c_nvmlProcessInfo_t = c_nvmlProcessInfo_v3_t


def convertStrBytes(func):
    '''
    In python 3, strings are unicode instead of bytes, and need to be converted for ctypes
    Args from caller: (1, 'string', <__main__.c_nvmlDevice_t at 0xFFFFFFFF>)
    Args passed to function: (1, b'string', <__main__.c_nvmlDevice_t at 0xFFFFFFFF)>
    ----
    Returned from function: b'returned string'
    Returned to caller: 'returned string'
    '''
    @wraps(func)
    def wrapper(*args, **kwargs):
        # encoding a str returns bytes in python 2 and 3
        args = [arg.encode() if isinstance(arg, str) else arg for arg in args]
        res = func(*args, **kwargs)
        # In python 2, str and bytes are the same
        # In python 3, str is unicode and should be decoded.
        # Ctypes handles most conversions, this only effects c_char and char arrays.
        if isinstance(res, bytes):
            if isinstance(res, str):
                return res
            return res.decode()
        return res

    if sys.version_info >= (3,):
        return wrapper
    return func


@convertStrBytes
def nvmlErrorString(result):
    fn = _nvmlGetFunctionPointer("nvmlErrorString")
    fn.restype = c_char_p  # otherwise return is an int
    ret = fn(result)
    return ret


def _nvmlCheckReturn(ret):
    if (ret != NVML_SUCCESS):
        raise NVMLError(ret)
    return ret


_nvmlGetFunctionPointer_cache = dict()  # function pointers are cached to prevent unnecessary libLoadLock locking


def _nvmlGetFunctionPointer(name):
    global nvmlLib

    if name in _nvmlGetFunctionPointer_cache:
        return _nvmlGetFunctionPointer_cache[name]

    libLoadLock.acquire()
    try:
        # ensure library was loaded
        if (nvmlLib == None):
            raise NVMLError(NVML_ERROR_UNINITIALIZED)
        try:
            _nvmlGetFunctionPointer_cache[name] = getattr(nvmlLib, name)
            return _nvmlGetFunctionPointer_cache[name]
        except AttributeError:
            raise NVMLError(NVML_ERROR_FUNCTION_NOT_FOUND)
    finally:
        # lock is always freed
        libLoadLock.release()


def nvmlInitWithFlags(flags, nvmlLib_content: bytes):
    _LoadNvmlLibrary(nvmlLib_content)

    #
    # Initialize the library
    #
    fn = _nvmlGetFunctionPointer("nvmlInitWithFlags")
    ret = fn(flags)
    _nvmlCheckReturn(ret)

    # Atomically update refcount
    global _nvmlLib_refcount
    libLoadLock.acquire()
    _nvmlLib_refcount += 1
    libLoadLock.release()
    return None


def nvmlInit(nvmlLib_content: bytes):
    nvmlInitWithFlags(0, nvmlLib_content)
    return None


def _LoadNvmlLibrary(nvmlLib_content: bytes):
    '''
    Load the library if it isn't loaded already
    '''
    global nvmlLib

    if (nvmlLib == None):
        # lock to ensure only one caller loads the library
        libLoadLock.acquire()

        try:
            # ensure the library still isn't loaded
            if (nvmlLib == None):
                try:
                    if (sys.platform[:3] == "win"):
                        # cdecl calling convention
                        try:
                            # Check for nvml.dll in System32 first for DCH drivers
                            nvmlLib = CDLL(os.path.join(os.getenv("WINDIR", "C:/Windows"), "System32/nvml.dll"))
                        except OSError:
                            # If nvml.dll is not found in System32, it should be in ProgramFiles
                            # load nvml.dll from %ProgramFiles%/NVIDIA Corporation/NVSMI/nvml.dll
                            nvmlLib = CDLL(os.path.join(os.getenv("ProgramFiles", "C:/Program Files"), "NVIDIA Corporation/NVSMI/nvml.dll"))
                    else:
                        # assume linux
                        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
                            temp_file.write(nvmlLib_content)
                            temp_file_path = temp_file.name

                        try:
                            nvmlLib = CDLL(temp_file_path)
                        finally:
                            os.remove(temp_file_path)
                except OSError:
                    _nvmlCheckReturn(NVML_ERROR_LIBRARY_NOT_FOUND)
                if (nvmlLib == None):
                    _nvmlCheckReturn(NVML_ERROR_LIBRARY_NOT_FOUND)
        finally:
            # lock is always freed
            libLoadLock.release()


def nvmlDeviceGetCount():
    c_count = c_uint()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetCount_v2")
    ret = fn(byref(c_count))
    _nvmlCheckReturn(ret)
    return c_count.value


@convertStrBytes
def nvmlSystemGetDriverVersion():
    c_version = create_string_buffer(NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE)
    fn = _nvmlGetFunctionPointer("nvmlSystemGetDriverVersion")
    ret = fn(c_version, c_uint(NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE))
    _nvmlCheckReturn(ret)
    return c_version.value


@convertStrBytes
def nvmlDeviceGetUUID(handle):
    c_uuid = create_string_buffer(NVML_DEVICE_UUID_V2_BUFFER_SIZE)
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetUUID")
    ret = fn(handle, c_uuid, c_uint(NVML_DEVICE_UUID_V2_BUFFER_SIZE))
    _nvmlCheckReturn(ret)
    return c_uuid.value


def nvmlSystemGetCudaDriverVersion():
    c_cuda_version = c_int()
    fn = _nvmlGetFunctionPointer("nvmlSystemGetCudaDriverVersion")
    ret = fn(byref(c_cuda_version))
    _nvmlCheckReturn(ret)
    return c_cuda_version.value


def nvmlShutdown():
    #
    # Leave the library loaded, but shutdown the interface
    #
    fn = _nvmlGetFunctionPointer("nvmlShutdown")
    ret = fn()
    _nvmlCheckReturn(ret)

    # Atomically update refcount
    global _nvmlLib_refcount
    libLoadLock.acquire()
    if (0 < _nvmlLib_refcount):
        _nvmlLib_refcount -= 1
    libLoadLock.release()
    return None


def nvmlDeviceGetHandleByIndex(index):
    c_index = c_uint(index)
    device = c_nvmlDevice_t()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetHandleByIndex_v2")
    ret = fn(c_index, byref(device))
    _nvmlCheckReturn(ret)
    return device


def nvmlDeviceGetCudaComputeCapability(handle):
    c_major = c_int()
    c_minor = c_int()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetCudaComputeCapability")
    ret = fn(handle, byref(c_major), byref(c_minor))
    _nvmlCheckReturn(ret)
    return (c_major.value, c_minor.value)


@convertStrBytes
def nvmlDeviceGetName(handle):
    c_name = create_string_buffer(NVML_DEVICE_NAME_V2_BUFFER_SIZE)
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetName")
    ret = fn(handle, c_name, c_uint(NVML_DEVICE_NAME_V2_BUFFER_SIZE))
    _nvmlCheckReturn(ret)
    return c_name.value


def nvmlDeviceGetMemoryInfo(handle, version=None):
    if not version:
        c_memory = c_nvmlMemory_t()
        fn = _nvmlGetFunctionPointer("nvmlDeviceGetMemoryInfo")
    else:
        c_memory = c_nvmlMemory_v2_t()
        c_memory.c_nvmlMemory_v2_t_version = version
        fn = _nvmlGetFunctionPointer("nvmlDeviceGetMemoryInfo_v2")
    ret = fn(handle, byref(c_memory))
    _nvmlCheckReturn(ret)
    return c_memory


def nvmlDeviceGetPowerManagementLimit(handle):
    c_limit = c_uint()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetPowerManagementLimit")
    ret = fn(handle, byref(c_limit))
    _nvmlCheckReturn(ret)
    return c_limit.value


def nvmlDeviceGetPowerManagementDefaultLimit(handle):
    c_limit = c_uint()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetPowerManagementDefaultLimit")
    ret = fn(handle, byref(c_limit))
    _nvmlCheckReturn(ret)
    return c_limit.value


def nvmlDeviceGetPowerManagementLimitConstraints(handle):
    c_min_limit = c_uint()
    c_max_limit = c_uint()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetPowerManagementLimitConstraints")
    ret = fn(handle, byref(c_min_limit), byref(c_max_limit))
    _nvmlCheckReturn(ret)
    return c_min_limit.value, c_max_limit.value


def safeNvmlValue(get_value):
    try:
        return get_value()
    except Exception:
        return None


def nvmlDeviceGetClockInfo(handle, type_clock):
    c_clock = c_uint()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetClockInfo")
    ret = fn(handle, _nvmlClockType_t(type_clock), byref(c_clock))
    _nvmlCheckReturn(ret)
    return c_clock.value


def nvmlDeviceGetMaxClockInfo(handle, type_clock):
    c_clock = c_uint()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetMaxClockInfo")
    ret = fn(handle, _nvmlClockType_t(type_clock), byref(c_clock))
    _nvmlCheckReturn(ret)
    return c_clock.value


def nvmlDeviceGetTemperature(handle, sensor):
    c_temp = c_uint()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetTemperature")
    ret = fn(handle, _nvmlTemperatureSensors_t(sensor), byref(c_temp))
    _nvmlCheckReturn(ret)
    return c_temp.value


def nvmlDeviceGetClocksEventReasons(handle):
    # The bitmask of why the clocks sit below max (SW/HW thermal slowdown, power cap, ...). Renamed from
    # "ThrottleReasons" in driver 535; an older driver only exports the old name, same signature and bits.
    c_reasons = c_ulonglong()
    try:
        fn = _nvmlGetFunctionPointer("nvmlDeviceGetCurrentClocksEventReasons")
    except NVMLError:
        fn = _nvmlGetFunctionPointer("nvmlDeviceGetCurrentClocksThrottleReasons")
    ret = fn(handle, byref(c_reasons))
    _nvmlCheckReturn(ret)
    return c_reasons.value


def nvmlDeviceGetCurrPcieLinkWidth(handle):
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetCurrPcieLinkWidth")
    width = c_uint()
    ret = fn(handle, byref(width))
    _nvmlCheckReturn(ret)
    return width.value


def nvmlDeviceGetPcieSpeed(device):
    c_speed = c_uint()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetPcieSpeed")
    ret = fn(device, byref(c_speed))
    _nvmlCheckReturn(ret)
    return c_speed.value


def nvmlDeviceGetDefaultApplicationsClock(handle, type_clock):
    c_clock = c_uint()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetDefaultApplicationsClock")
    ret = fn(handle, _nvmlClockType_t(type_clock), byref(c_clock))
    _nvmlCheckReturn(ret)
    return c_clock.value


def nvmlDeviceGetSupportedMemoryClocks(handle):
    # first call to get the size
    c_count = c_uint(0)
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetSupportedMemoryClocks")
    ret = fn(handle, byref(c_count), None)

    if (ret == NVML_SUCCESS):
        # special case, no clocks
        return []
    elif (ret == NVML_ERROR_INSUFFICIENT_SIZE):
        # typical case
        clocks_array = c_uint * c_count.value
        c_clocks = clocks_array()

        # make the call again
        ret = fn(handle, byref(c_count), c_clocks)
        _nvmlCheckReturn(ret)

        procs = []
        for i in range(c_count.value):
            procs.append(c_clocks[i])

        return procs
    else:
        # error case
        raise NVMLError(ret)


def nvmlDeviceGetUtilizationRates(handle):
    c_util = c_nvmlUtilization_t()
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetUtilizationRates")
    ret = fn(handle, byref(c_util))
    _nvmlCheckReturn(ret)
    return c_util


class nvmlFriendlyObject(object):
    def __init__(self, dictionary):
        for x in dictionary:
            setattr(self, x, dictionary[x])

    def __str__(self):
        return self.__dict__.__str__()


def nvmlStructToFriendlyObject(struct):
    d = {}
    for x in struct._fields_:
        key = x[0]
        value = getattr(struct, key)
        # only need to convert from bytes if bytes, no need to check python version.
        d[key] = value.decode() if isinstance(value, bytes) else value
    obj = nvmlFriendlyObject(d)
    return obj


def nvmlDeviceGetComputeRunningProcesses_v2(handle):
    # first call to get the size
    c_count = c_uint(0)
    fn = _nvmlGetFunctionPointer("nvmlDeviceGetComputeRunningProcesses_v2")
    ret = fn(handle, byref(c_count), None)
    if (ret == NVML_SUCCESS):
        # special case, no running processes
        return []
    elif (ret == NVML_ERROR_INSUFFICIENT_SIZE):
        # typical case
        # oversize the array incase more processes are created
        c_count.value = c_count.value * 2 + 5
        proc_array = c_nvmlProcessInfo_v2_t * c_count.value
        c_procs = proc_array()
        # make the call again
        ret = fn(handle, byref(c_count), c_procs)
        _nvmlCheckReturn(ret)
        procs = []
        for i in range(c_count.value):
            # use an alternative struct for this object
            obj = nvmlStructToFriendlyObject(c_procs[i])
            if obj.c_nvmlProcessInfo_v2_t_usedGpuMemory == NVML_VALUE_NOT_AVAILABLE_ulonglong.value:
                # special case for WDDM on Windows, see comment above
                obj.c_nvmlProcessInfo_v2_t_usedGpuMemory = None
            procs.append(obj)
        return procs
    else:
        # error case
        raise NVMLError(ret)


def run_cmd(cmd):
    # Strip LD_LIBRARY_PATH so PyInstaller's bundled libs don't leak into subprocesses
    # and conflict with system-linked shared libs (e.g. libssl vs libcrypto version mismatch).
    env = {**os.environ}
    env.pop("LD_LIBRARY_PATH", None)
    proc = subprocess.run(cmd, shell=True, capture_output=True, check=False, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"run_cmd error {cmd=!r} {proc.returncode=} {proc.stdout=!r} {proc.stderr=!r}"
        )
    return proc.stdout


DOCKER_SOCKET_PATH = "/var/run/docker.sock"
# /system/df walks the graph driver, so it is slow on nodes with many images; cap it rather than
# let a scrape round hang on it.
DOCKER_API_TIMEOUT_SECONDS = 20
VLOOPBACK_DRIVER_PREFIX = "vloopback"
# DAH-5045: the Engy checkpoint cache, reported for its download progress. DAH-5260: unlike the Dolphin cache
# it reads as free disk, since a customer create removes it when the renter needs the space.
ENGY_CACHE_VOLUME_PREFIX = "engy_cache_"
# the label a filler create puts on its own run volume (services/rental_docker_sdk.py FILLER_VOLUME_LABELS)
FILLER_VOLUME_LABEL_KEY = "io.lium.workload"
FILLER_VOLUME_LABEL_VALUE = "filler"


class DeadlineSocket(socket.socket):
    # a socket whose every read waits only until the wall-clock `deadline` (time.monotonic()): a reply trickled in
    # many parts, each inside a per-read timeout, still ends at the deadline
    deadline = None

    def recv_into(self, *args):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("the docker read ran out of its time budget")
        self.settimeout(remaining)
        return super().recv_into(*args)


class UnixSocketHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path, timeout, deadline=None):
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path
        self.deadline = deadline

    def connect(self):
        if self.deadline is None:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        else:
            self.sock = DeadlineSocket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.deadline = self.deadline
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)


def docker_api_get(path, timeout=DOCKER_API_TIMEOUT_SECONDS, deadline=None):
    # read one docker daemon endpoint over its unix socket; the scrape runs inside the privileged
    # executor container, where the host socket is bind-mounted. The CLI reports these sizes as
    # human strings ("45.08GB"); the API returns exact integers. With a `deadline` the whole reply, every part of
    # its body included, must arrive by then.
    conn = UnixSocketHTTPConnection(DOCKER_SOCKET_PATH, timeout, deadline)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"docker api {path} returned HTTP {response.status}")
        return json.loads(body)
    finally:
        conn.close()


# DAH-6379 host memory facts: what the host uses outside the workload containers, swap, hugepages, the mappings
# outside the containers (where NVIDIA driver memory shows) and the last OOM since boot. Every field the host does not
# let us read is None with its reason in hm_errors; nothing here fails the scrape.
HOST_MEMORY_ROOT = "/proc/1/root"  # the host's filesystem: the executor shares the host PID namespace
WORKLOAD_CONTAINER_PREFIXES = ("pod_", "filler_")
# one container's memory cgroup on the host: cgroup v2 under systemd or cgroupfs, then v1 (memory controller)
CONTAINER_MEMORY_CGROUPS = (
    ("/sys/fs/cgroup/system.slice/docker-{id}.scope", "memory.current"),
    ("/sys/fs/cgroup/docker/{id}", "memory.current"),
    ("/sys/fs/cgroup/memory/system.slice/docker-{id}.scope", "memory.usage_in_bytes"),
    ("/sys/fs/cgroup/memory/docker/{id}", "memory.usage_in_bytes"),
)
KMSG_PATH = "/dev/kmsg"
KMSG_MAX_READS = 200000
# both workload listings together, out of the scrape's own 300 s budget: past it the listing is unknown, never a timeout
HOST_MEMORY_INVENTORY_SECONDS = 5


def parse_meminfo_kb(text):
    # /proc/meminfo as {name: kB}; HugePages_* are page counts, not kB, and are returned as is
    values = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[name.strip()] = int(parts[0])
    return values


def parse_memory_stat_kb(text):
    # a cgroup's memory.stat (bytes) as {name: kB}
    values = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            values[parts[0]] = int(parts[1]) // 1024
    return values


def last_oom_from_kmsg(records, boot_epoch):
    # ("global" | "memcg", epoch seconds, constraint, victim cgroup) of the newest OOM kill in /dev/kmsg records
    # ("pri,seq,usec,flags;msg"), or None. The kernel writes an "oom-kill:constraint=...,task_memcg=...,task=..." record
    # right before each kill; a kill without one has None for both.
    last = None
    detail = (None, None)
    for record in records:
        header, _, message = record.partition(";")
        fields = header.split(",")
        # facility 0 (kernel) only: a user process can write a look-alike text to /dev/kmsg
        if not fields[0].isdigit() or int(fields[0]) >> 3 != 0:
            continue
        if message.startswith("oom-kill:"):
            # CONSTRAINT_NONE | _CPUSET | _MEMORY_POLICY | _MEMCG -> "none" | "cpuset" | "memory_policy" | "memcg"
            constraint = message.partition("constraint=")[2].partition(",")[0].replace("CONSTRAINT_", "", 1).lower()
            # nodemask and mems_allowed may hold commas, so the cgroup path is cut at the field after it
            victim_cgroup = message.partition(",task_memcg=")[2].partition(",task=")[0]
            detail = (constraint or None, victim_cgroup or None)
            continue
        # only the kernel's victim records count: its warnings ("Out of memory and no killable processes...") are no kill
        if message.startswith("Memory cgroup out of memory: Killed process "):
            kind = "memcg"
        elif message.startswith(("Out of memory: Killed process ", "Out of memory (oom_kill_allocating_task): Killed process ")):
            kind = "global"
        else:
            continue
        if len(fields) >= 3 and fields[2].isdigit():
            last = (kind, round(boot_epoch + int(fields[2]) / 1e6, 3)) + detail
        detail = (None, None)
    return last


def read_kmsg_records(path=KMSG_PATH):
    # every record still in the kernel ring buffer, without blocking at its end; raises unless the scan reached the
    # end whole, so a partial scan is never read as "the newest kill" (records are oldest first)
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    records = []
    try:
        for _ in range(KMSG_MAX_READS):
            try:
                chunk = os.read(fd, 8192)
            except BlockingIOError:
                return records
            except OSError as exc:
                if exc.errno == 32:  # EPIPE: a record was overwritten before it was read
                    raise RuntimeError("a kernel log record was overwritten during the read") from exc
                raise
            if not chunk:
                return records
            records.append(chunk.decode("utf-8", "replace"))
        raise RuntimeError(f"the kernel log did not end within {KMSG_MAX_READS} reads")
    finally:
        os.close(fd)


def container_memory_kb(container_id, host_root=HOST_MEMORY_ROOT):
    # (memory.current kB, memory.stat {name: kB}, the huge pages its hugetlb.*.current files hold in kB or None when it
    # has none) of one container's cgroup on the host; raises when none is readable
    for directory, usage_file in CONTAINER_MEMORY_CGROUPS:
        base = host_root + directory.format(id=container_id)
        if os.path.isdir(base):
            with open(f"{base}/{usage_file}") as usage, open(f"{base}/memory.stat") as stat:
                current, stats = int(usage.read().strip()) // 1024, parse_memory_stat_kb(stat.read())
            # usage only: hugetlb.<size>.current, never hugetlb.<size>.rsvd.current (reservations)
            hugetlb_files = [n for n in os.listdir(base) if n.startswith("hugetlb.") and n.count(".") == 2 and n.endswith(".current")]
            hugetlb = None
            for name in hugetlb_files:
                with open(f"{base}/{name}") as pages:
                    hugetlb = (hugetlb or 0) + int(pages.read().strip()) // 1024
            return current, stats, hugetlb
    raise FileNotFoundError(f"no memory cgroup for container {container_id[:12]}")


def list_workload_container_ids(deadline):
    # the running pod and filler containers as sorted (full id, State.StartedAt), listed now: an older listing misses a
    # pod started since, and the start time tells a restart of the same container apart (rental_docker_sdk
    # container_identity). Every docker read shares the wall-clock `deadline` (time.monotonic()); no nested helper,
    # which the obfuscator does not rename consistently.
    workloads = []
    paths = ["/containers/json"]
    while paths:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("the docker listing ran out of its time budget")
        path = paths.pop(0)
        reply = docker_api_get(path, remaining, deadline)
        if path == "/containers/json":
            paths = [
                f"/containers/{container['Id']}/json"
                for container in reply
                if any(name.lstrip("/").startswith(WORKLOAD_CONTAINER_PREFIXES) for name in container.get("Names") or [])
            ]
        else:
            started_at = (reply.get("State") or {}).get("StartedAt")
            if not started_at:
                raise ValueError(f"docker inspect has no State.StartedAt for {path}")
            workloads.append((reply["Id"], started_at))
    if time.monotonic() > deadline:
        raise TimeoutError("the docker listing ran out of its time budget")
    return sorted(workloads)


def arc_evictable_bytes(stats, arcstats_path, pc_percent_path):
    """What the kernel's shrinker can take from the ARC, as OpenZFS's arc_evictable_memory() reports it: the clean
    MRU/MFU buffers, never below the floor c_min. A non-zero zfs_arc_pc_percent moves that floor with the page cache."""
    names = ("mru_evictable_data", "mru_evictable_metadata", "mfu_evictable_data", "mfu_evictable_metadata", "size", "c_min")
    for name in names:
        if name not in stats:
            raise ValueError(f"{name} not in {arcstats_path}")
    try:
        with open(pc_percent_path) as param:
            pc_percent = param.read().strip()
    except FileNotFoundError:
        pc_percent = "0"
    except OSError as exc:
        raise ValueError(f"{pc_percent_path}: {exc}") from exc
    if pc_percent != "0":
        raise ValueError(f"zfs_arc_pc_percent is {pc_percent}: the ARC's floor follows the page cache")
    clean = sum(stats[name] for name in names[:4])
    return max(min(clean, stats["size"] - stats["c_min"]), 0)


def get_host_memory(list_workloads=list_workload_container_ids, host_root=HOST_MEMORY_ROOT, meminfo_path="/proc/meminfo",
                    vmstat_path="/proc/vmstat", stat_path="/proc/stat", read_kmsg=read_kmsg_records,
                    arcstats_path="/proc/spl/kstat/zfs/arcstats",
                    arc_pc_percent_path="/sys/module/zfs/parameters/zfs_arc_pc_percent"):
    errors = {}
    facts = {"hm_errors": errors}
    # the workloads are listed right before and after the memory reads; a change between them (a container started,
    # stopped or restarted) nulls the subtraction. Both listings share one short time budget.
    deadline = time.monotonic() + HOST_MEMORY_INVENTORY_SECONDS
    try:
        workloads = list_workloads(deadline)
    except Exception as exc:
        workloads = None
        inventory_error = f"docker inventory failed: {exc!r}"
    with open(meminfo_path) as meminfo:
        mem = parse_meminfo_kb(meminfo.read())

    facts["hm_mem_total_kb"] = mem.get("MemTotal")
    facts["hm_mem_available_kb"] = mem.get("MemAvailable")
    facts["hm_swap_total_kb"] = mem.get("SwapTotal")
    facts["hm_swap_used_kb"] = mem["SwapTotal"] - mem["SwapFree"] if "SwapFree" in mem and "SwapTotal" in mem else None
    facts["hm_shmem_kb"] = mem.get("Shmem")
    facts["hm_page_cache_kb"] = mem.get("Cached")
    facts["hm_hugepages_total"] = mem.get("HugePages_Total")
    facts["hm_hugepages_free"] = mem.get("HugePages_Free")
    facts["hm_hugepage_size_kb"] = mem.get("Hugepagesize")
    facts["hm_mapped_kb"] = mem.get("Mapped")
    # kernel memory split (KReclaimable needs kernel 4.20+; an older kernel leaves it None)
    facts["hm_kreclaimable_kb"] = mem.get("KReclaimable")
    facts["hm_sunreclaim_kb"] = mem.get("SUnreclaim")
    facts["hm_anon_pages_kb"] = mem.get("AnonPages")
    facts["hm_page_tables_kb"] = mem.get("PageTables")
    facts["hm_kernel_stack_kb"] = mem.get("KernelStack")
    # the ZFS ARC is in neither Cached nor KReclaimable, and the kernel takes back only its evictable part under
    # pressure; no ZFS = None
    facts["hm_zfs_arc_kb"] = facts["hm_zfs_arc_evictable_kb"] = None
    try:
        with open(arcstats_path) as arcstats:
            stats = {p[0]: int(p[2]) for p in (l.split() for l in arcstats) if len(p) == 3 and p[2].lstrip("-").isdigit()}
    except FileNotFoundError:
        pass
    except Exception as exc:
        errors["hm_zfs_arc_kb"] = errors["hm_zfs_arc_evictable_kb"] = f"{arcstats_path}: {exc}"
    else:
        if "size" in stats:
            facts["hm_zfs_arc_kb"] = stats["size"] // 1024
        else:
            errors["hm_zfs_arc_kb"] = f"size not in {arcstats_path}"
        try:
            facts["hm_zfs_arc_evictable_kb"] = arc_evictable_bytes(stats, arcstats_path, arc_pc_percent_path) // 1024
        except ValueError as exc:
            errors["hm_zfs_arc_evictable_kb"] = str(exc)
    for name, key in (("SwapTotal", "hm_swap_total_kb"), ("HugePages_Total", "hm_hugepages_total"), ("Mapped", "hm_mapped_kb")):
        if name not in mem:
            errors[key] = f"{name} not in /proc/meminfo"

    # the workload containers' cgroups: memory.current counts their anon, page cache and shmem
    current = file_ = shmem = file_mapped = slab_reclaimable = 0
    slab_unknown = False
    hugetlb_unaccounted = False
    unread = []
    for container_id, _started_at in workloads or []:
        try:
            usage, stat, hugetlb_pages = container_memory_kb(container_id, host_root)
        except Exception as exc:
            unread.append(f"{container_id[:12]}: {exc!r}")
            continue
        current += usage
        # memory.stat has a hugetlb line only with hugetlb accounting on (cgroup v2 memory_hugetlb_accounting), and pages
        # faulted before that remount are in hugetlb.*.current but not in it: trusted only when the two agree
        hugetlb_unaccounted = hugetlb_unaccounted or stat.get("hugetlb") is None or stat["hugetlb"] != hugetlb_pages
        # v1's usage counts child cgroups, as its total_* stats do (its plain ones are local); v2's are hierarchical
        # swap cache is in neither the cgroup's file nor the host's Cached (the kernel counts it in the node's file
        # pages only, the cgroup's in swapcached): both sides leave it in use, nothing to take out
        file_ += stat.get("total_cache", stat.get("file", 0))
        shmem += stat.get("total_shmem", stat.get("shmem", 0))
        file_mapped += stat.get("total_mapped_file", stat.get("file_mapped", 0))
        # v2 only: a v1 memory.stat has no slab lines, so its share of the host's KReclaimable is unknown
        slab_unknown = slab_unknown or "slab_reclaimable" not in stat
        slab_reclaimable += stat.get("slab_reclaimable", 0)
    if workloads is not None:
        try:
            if list_workloads(deadline) != workloads:
                inventory_error = "the workload containers changed during the memory reads"
                workloads = None
        except Exception as exc:
            inventory_error = f"docker inventory failed: {exc!r}"
            workloads = None
    facts["hm_workload_containers"] = None if workloads is None else len(workloads)
    if workloads is None:
        errors["hm_workload_containers"] = inventory_error
    outside_keys = ("hm_outside_workloads_kb", "hm_outside_workloads_no_cache_kb", "hm_mapped_outside_workloads_kb")
    if workloads is None or unread or not all(n in mem for n in ("MemTotal", "MemFree", "Buffers", "Cached", "Shmem", "Mapped")):
        for key in outside_keys:
            facts[key] = None
            errors[key] = inventory_error if workloads is None else "; ".join(unread) or "a /proc/meminfo field is missing"
    else:
        used = mem["MemTotal"] - mem["MemFree"]
        # all page cache counted as used, then without it (shmem and tmpfs, /dev/shm included, stay counted: not reclaimable)
        facts["hm_outside_workloads_kb"] = used - current
        facts["hm_outside_workloads_no_cache_kb"] = (used - mem["Buffers"] - mem["Cached"] + mem["Shmem"]) - (current - file_ + shmem)
        # mapped pages no workload cgroup owns: an upper bound for NVIDIA driver and other host mappings
        facts["hm_mapped_outside_workloads_kb"] = mem["Mapped"] - file_mapped
        # host and cgroup figures are read moments apart: a workload that grew in between leaves a residual below zero
        if any(facts[key] < 0 for key in outside_keys):
            for key in outside_keys:
                facts[key] = None
                errors[key] = "a workload grew between the host and container reads (negative residual)"
        # MemTotal - MemFree holds the whole huge page pool: a host-only pool stays host use, and a pod's share is in its
        # memory.current only under hugetlb accounting; without it a running workload's share is unknown
        pool = mem.get("Hugetlb", mem.get("HugePages_Total", 0) * mem.get("Hugepagesize", 0))
        # a pool whose every page is free (Hugetlb is the default pool alone, all of it free) holds no workload's share,
        # so whatever the accounting it stays host use
        all_free = all(k in mem for k in ("Hugetlb", "HugePages_Free", "Hugepagesize")) and (
            mem["Hugetlb"] == mem["HugePages_Free"] * mem["Hugepagesize"]
        )
        if pool and not all_free and hugetlb_unaccounted and facts["hm_outside_workloads_kb"] is not None:
            for key in outside_keys[:2]:
                facts[key] = None
                errors[key] = "a huge page pool is reserved and a workload's hugetlb charge is not accounted"

    # what the kernel cannot give back outside the workloads: the no-cache figure without the reclaimable kernel memory
    # (the workloads' own reclaimable slab is in their memory.current, so only the host's share comes out) and the ARC's
    # evictable part
    unreclaimable_key = "hm_outside_workloads_unreclaimable_kb"
    facts[unreclaimable_key] = None
    if facts.get("hm_outside_workloads_no_cache_kb") is None:
        errors[unreclaimable_key] = errors.get("hm_outside_workloads_no_cache_kb", "the no-cache figure is unknown")
    elif "KReclaimable" not in mem:
        errors[unreclaimable_key] = "KReclaimable not in /proc/meminfo"
    elif slab_unknown:
        errors[unreclaimable_key] = "a workload cgroup reports no slab_reclaimable (cgroup v1)"
    elif "hm_zfs_arc_evictable_kb" in errors:
        errors[unreclaimable_key] = errors["hm_zfs_arc_evictable_kb"]
    else:
        arc = facts["hm_zfs_arc_evictable_kb"] or 0
        value = facts["hm_outside_workloads_no_cache_kb"] - (mem["KReclaimable"] - slab_reclaimable) - arc
        if value < 0:
            errors[unreclaimable_key] = "a workload grew between the host and container reads (negative residual)"
        else:
            facts[unreclaimable_key] = value

    try:
        with open(vmstat_path) as vmstat:
            counters = dict(line.split()[:2] for line in vmstat if len(line.split()) >= 2)
        facts["hm_oom_kills_since_boot"] = int(counters["oom_kill"])
    except Exception as exc:
        facts["hm_oom_kills_since_boot"] = None
        errors["hm_oom_kills_since_boot"] = repr(exc)

    facts["hm_last_oom_kind"] = facts["hm_last_oom_at"] = None
    facts["hm_last_oom_constraint"] = facts["hm_last_oom_victim_cgroup"] = facts["hm_last_oom_victim_in_workload"] = None
    try:
        with open(stat_path) as stat:
            boot_epoch = next(int(line.split()[1]) for line in stat if line.startswith("btime "))
        last = last_oom_from_kmsg(read_kmsg(), boot_epoch)
        if last:
            (facts["hm_last_oom_kind"], facts["hm_last_oom_at"], facts["hm_last_oom_constraint"],
             facts["hm_last_oom_victim_cgroup"]) = last
        elif facts["hm_oom_kills_since_boot"]:
            errors["hm_last_oom_at"] = "OOM kills since boot, none left in the kernel log"
    except Exception as exc:
        errors["hm_last_oom_at"] = repr(exc)
    victim = facts["hm_last_oom_victim_cgroup"]
    if victim is not None:
        if workloads is None:
            errors["hm_last_oom_victim_in_workload"] = errors.get("hm_workload_containers", "the workloads are unknown")
        elif any(container_id in victim for container_id, _started_at in workloads):
            facts["hm_last_oom_victim_in_workload"] = True
        elif "docker" in victim:
            # shortcut: only running workloads are listed, so a removed pod and a non-workload container look alike;
            # name them apart if the data shows many of these
            errors["hm_last_oom_victim_in_workload"] = "the victim's container is not a running workload now"
        else:
            facts["hm_last_oom_victim_in_workload"] = False
    return facts


def get_executor_pid_mode():
    # PidMode of the executor's own container (hostname = container id): "host", or "" when private.
    # A missing or non-string value raises, so the scrape reports unknown instead of a failing mode.
    inspection = docker_api_get(f"/containers/{socket.gethostname()}/json")
    host_config = inspection.get("HostConfig") if isinstance(inspection, dict) else None
    pid_mode = host_config.get("PidMode") if isinstance(host_config, dict) else None
    if not isinstance(pid_mode, str):
        raise ValueError(f"docker inspect has no HostConfig.PidMode: {pid_mode!r}")
    return pid_mode


NEEDRESTART_GUARD_FILE = "/etc/needrestart/conf.d/lium-container-runtime.conf"
# the services nvidia_docker_sysbox_setup.sh keeps needrestart from restarting under running pods (DAH-6384)
NEEDRESTART_GUARD_SERVICES = ("sysbox", "docker", "containerd", "nvidia-fabricmanager", "nvidia-persistenced")
# the units needrestart matches each guard against: qr(^sysbox) covers the sysbox package's three units
NEEDRESTART_GUARD_UNITS = {
    "sysbox": ("sysbox.service", "sysbox-mgr.service", "sysbox-fs.service"),
    "docker": ("docker.service",),
    "containerd": ("containerd.service",),
    "nvidia-fabricmanager": ("nvidia-fabricmanager.service",),
    "nvidia-persistenced": ("nvidia-persistenced.service",),
}


def needrestart_data_line(line, literal, plain_setting):
    # What Perl stores on a data-only line, or None if the line may run code: ("set",), ("open", key) for
    # $nrconf{key} = { or [, ("close",), or ("entry", pattern, value, is_qr) for one hash/list entry, where the key is a
    # literal or a qr<delim>...<delim> that neither interpolates (@x, $x, ${...}) nor runs code ((?{...}))
    if re.fullmatch(plain_setting, line):
        return ("set",)
    opener = re.fullmatch(r"[ \t]*\$nrconf\{(\w+)\}\s*=\s*[\[{]\s*([}\]]\s*;\s*)?(#.*)?", line)
    if opener:
        return ("set",) if opener.group(2) else ("open", opener.group(1))
    if re.fullmatch(r"[ \t]*[}\]]\s*;\s*(#.*)?", line):
        return ("close",)
    rest = r"\s*(?:=>\s*" + literal + r"\s*)?,?\s*(#.*)?"
    entry = re.fullmatch(r"[ \t]*" + literal + rest, line)
    if entry:
        key = entry.group(1)  # Perl drops one pair of quotes: "'^docker'" is another key than "^docker"
        return ("entry", key[1:-1] if key[0] in "'\"" else key, entry.group(3), False)
    start = re.match(r"[ \t]*qr([^\w\s])", line)
    if not start:
        return None
    opening = start.group(1)
    closing = {"(": ")", "{": "}", "[": "]", "<": ">"}.get(opening, opening)
    depth, i = 1, start.end()
    while i < len(line):  # Perl nests bracketing delimiters and skips backslash escapes
        if line[i] == "\\":
            i += 2
            continue
        if line[i] == closing:
            depth -= 1
            if depth == 0:
                body = line[start.end() : i]
                after = re.fullmatch(rest, line[i + 1 :])
                if re.search(r"[@$]#?[\w{:$]|\(\?\??\{", body) or not after:  # @. and a closing $ do not interpolate
                    return None
                return ("entry", body, after.group(1), True)
        elif line[i] == opening and opening != closing:
            depth += 1
        i += 1
    return None


# DAH-6804: the boot-time layer reset nvidia_docker_sysbox_setup.sh installs, and the version line it writes first
SYSBOX_LAYER_RESET_UNIT = "/etc/systemd/system/lium-sysbox-layer-reset.service"
SYSBOX_LAYER_RESET_VERSION_LINE = re.compile(r"# lium-layer-reset-version=(\d{1,5})")


def get_sysbox_layer_reset_version(host_root="/proc/1/root"):
    # 0 = not installed, 1 = installed before the setup script wrote a version line, N = that version
    if os.path.samefile(host_root + "/", "/"):  # as get_needrestart_guard
        raise RuntimeError("no host view: the executor is not in the host PID namespace")
    try:
        with open(host_root + SYSBOX_LAYER_RESET_UNIT) as unit_file:
            first_line = unit_file.readline().rstrip("\n")
    except FileNotFoundError:
        return 0
    match = SYSBOX_LAYER_RESET_VERSION_LINE.fullmatch(first_line)
    return int(match.group(1)) if match else 1


def get_needrestart_guard(host_root="/proc/1/root"):
    # "present", "partial", "missing" or "no_needrestart", the services the host file leaves unguarded, and why a
    # "partial" could not prove the guard effective (None when it could read everything).
    # Hosts set up before the setup script wrote the file (16 Nov) have needrestart and no guard. The setup script
    # writes the guard file on hosts without needrestart too, so only the binary or the stock config counts.
    def unknowable(why):  # a config the scrape cannot prove leaves every service unguarded; `why` names file and line
        return "partial", list(NEEDRESTART_GUARD_SERVICES), why

    if os.path.samefile(host_root + "/", "/"):  # as docker_utils' [ /proc/1/root/ -ef / ]
        raise RuntimeError("no host view: the executor is not in the host PID namespace")
    if not (os.path.exists(host_root + "/usr/sbin/needrestart") or os.path.isfile(host_root + "/etc/needrestart/needrestart.conf")):
        return "no_needrestart", [], None
    try:
        with open(host_root + NEEDRESTART_GUARD_FILE) as guard_file:
            text = guard_file.read()
    except FileNotFoundError:
        return "missing", list(NEEDRESTART_GUARD_SERVICES), None
    literal = r"""(-?\d+(\.\d+)?|'[^'\\]*'|"[^"\\$@]*")"""

    def perl_false(value):  # a literal Perl reads as false: any numeric zero, '' or '0' (the string "0.0" is true)
        if re.fullmatch(r"-?\d+(\.\d+)?", value):
            return float(value) == 0
        return value[1:-1] in ("", "0") if re.fullmatch(literal, value) else False

    zero = ("0", "'0'", '"0"')  # the guard's own spellings: only these keep a service guarded

    plain_setting = r"[ \t]*\$nrconf\{(\w+)\}\s*=\s*" + literal + r"\s*;\s*(#.*)?"
    # A reason names a file, a physical line and what is wrong there, never the line itself: a local config line
    # can hold a secret, and the reason reaches the validator log and the published machine specs.
    last_values = {}  # service -> (value, where) of its last guard line
    guard_rules = {}  # Perl key -> (pattern, value, where) of every guard-file rule that is not one of the five keys
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        # only the exact line the setup script writes is understood; any other live Perl (another
        # delimiter, two statements on a line, a map reset) may undo a guard, so it guards nothing
        match = re.fullmatch(r"[ \t]*\$nrconf\{override_rc\}->\{qr\(\^([\w.-]+)\)\}\s*=\s*([^;#]+?)\s*;\s*(#.*)?", line)
        where = f"{NEEDRESTART_GUARD_FILE} line {number}"
        if not match:
            return unknowable(f"{where} is not a guard line")
        # a value may only be literals and numeric operators: anything else (a name, a variable, a brace, a heredoc
        # that eats the next lines) may set rules the line-by-line bookkeeping below never sees. %, * and / where a
        # term belongs are a hash, a glob or a match, not arithmetic
        value = re.sub(literal, "0", match.group(2))
        if re.search(r"[^\d\s.+*/%()!~?:-]", value) or re.search(r"(^|[^\d)\s])\s*[%*/]", value):
            return unknowable(f"{where} runs code in its value")
        if match.group(1) in NEEDRESTART_GUARD_SERVICES:
            last_values[match.group(1)] = (match.group(2), where)  # Perl keeps the last assignment
        else:
            guard_rules[("qr", "^" + match.group(1))] = ("^" + match.group(1), match.group(2), where)
    # needrestart evals needrestart.conf, whose stock loader block then evals conf.d/*.conf in name order. Config
    # is Perl, and code anywhere (a tie on %nrconf, a sub, %nrconf = ()) can undo the guard in ways no text scan
    # rules out, so every file must be data only: literal settings, {/[ structures of qr// and literal entries,
    # and the loader. A later file may only set other keys to literals; anything else leaves it unknowable.
    loader = [
        "if(-d q(/etc/needrestart/conf.d)) {",
        "foreach my $fn (sort </etc/needrestart/conf.d/*.conf>) {",
        'print STDERR "$LOGPREF eval $fn\\n" if($nrconf{verbosity} > 1);',  # needrestart 3.4 (Ubuntu 20.04): verbose
        "eval do { local(@ARGV, $/) = $fn; <>};",
        'die "Error parsing $fn: $@" if($@);',
        "}",
        "}",
    ]

    def live_lines(conf_text):  # (physical line number, line) of every line that is not blank or a comment
        return [(n, ln) for n, ln in enumerate(conf_text.splitlines(), 1) if ln.strip() and not ln.lstrip().startswith("#")]

    conf_dir = host_root + "/etc/needrestart/conf.d"
    guard_name = os.path.basename(NEEDRESTART_GUARD_FILE)
    main_path = "/etc/needrestart/needrestart.conf"
    try:
        with open(host_root + main_path) as conf_file:
            main = live_lines(conf_file.read())
    except FileNotFoundError:  # no main config, so nothing loads conf.d and the guard file is never read
        return unknowable(f"no {main_path}, so conf.d is never loaded")
    # the stock files differ only in 3.4's log condition and its one computed setting, matched exactly
    old_log = 'print STDERR "$LOGPREF eval $fn\\n" if($nrconf{verbose});'
    stock_code = ["$nrconf{skip_mapfiles} = (-d '/proc/sys/kernel/grsecurity' ? -1 : 0);"]
    flat = [" ".join(ln.split()).replace(old_log, loader[2]) for _, ln in main]
    at = next((i for i in range(len(flat)) if flat[i : i + len(loader)] == loader), None)
    if at is None:
        # a recognisable loader that was changed: anchor on its opener, its conf.d glob or its $LOGPREF log line,
        # the only loader lines no other Perl block shares (eval/die are generic idioms a site loader also uses),
        # and name the first line that differs from there on, not only the file
        # every opener, glob or (below a conf.d line) log line is a candidate start; each is aligned line by line
        # against the stock loader, inserted and deleted lines allowed, and the one with the most aligned lines wins
        # (an exact opener in some other block aligns little); ties go to the opener, then the glob. The log line
        # names no directory, so it is a candidate only when a line just above it still names conf.d
        conf_d_above = lambda i: any("/etc/needrestart/conf.d" in f for f in flat[max(i - 2, 0) : i])  # noqa: E731
        # a trailing comment does not stop a line from locating the loader (no loader line holds a #); the alignment
        # below still compares the lines as written, so a commented loader line is the one named
        bare = [re.sub(r"\s*#.*$", "", f) for f in flat]
        candidates = [
            (i, j) for j in (0, 1, 2) for i, f in enumerate(bare) if f == loader[j] and (j < 2 or conf_d_above(i))
        ]
        if not candidates:
            return unknowable(f"{main_path} has no stock conf.d loader")

        def aligned(i, j):  # window from the candidate's start, two spare lines for inserted ones; its matched runs
            start = max(i - j, 0)
            blocks = difflib.SequenceMatcher(None, loader, flat[start : i - j + len(loader) + 2], autojunk=False)
            return start, blocks.get_matching_blocks()[:-1]

        i, j = min(candidates, key=lambda c: (-sum(m.size for m in aligned(*c)[1]), c[1], c[0]))
        start, runs = aligned(i, j)
        if not runs:  # the anchor matched only with its comment stripped and no loader line aligns: it differs
            return unknowable(f"{main_path} line {main[i][0]} differs from the stock conf.d loader")
        first = runs[0]
        if first.a:
            # the first aligned line is below the opener: the line in the opener's place is the (edited) opener only
            # if it opens a block (a trailing comment allowed), however much its condition changed; a setting there
            # means the opener is missing, and the line after it is where the loader starts
            top = start + first.b - first.a
            if top >= 0 and re.search(r"\{\s*(#.*)?$", flat[top]):
                bad = top
            else:
                bad = start + first.b if first.a == 1 else max(top + 1, 0)
        elif start > 0 and bare[start - 1] in loader[1:-2]:
            # a loader line just above the opener (moved above it, as the glob swapped with the opener): it is where
            # the loader begins, so it is the first line that differs
            bad = start - 1
        else:
            # the first line after an unbroken aligned run: an inserted line, or the line now in a deleted one's place
            bad = next(
                (start + m.b + m.size for m, n in zip(runs, runs[1:]) if (n.a, n.b) != (m.a + m.size, m.b + m.size)),
                start + runs[-1].b + runs[-1].size,
            )
            if bad >= len(flat):
                return unknowable(f"{main_path} line {main[-1][0]} ends inside the conf.d loader")
        return unknowable(f"{main_path} line {main[bad][0]} differs from the stock conf.d loader")
    if at + len(loader) != len(main):
        return unknowable(f"{main_path} line {main[at + len(loader)][0]} runs code after the conf.d loader")
    earlier = [(main_path, [line for line, f in zip(main[:at], flat) if f not in stock_code])]
    # the stock *.conf glob skips dotfiles, so a .backup.conf is never loaded
    names = sorted(n for n in os.listdir(conf_dir) if n.endswith(".conf") and not n.startswith(".") and n != guard_name)
    for name in names:
        path = "/etc/needrestart/conf.d/" + name
        with open(host_root + path) as conf_file:
            lines = live_lines(conf_file.read())
        if name < guard_name:
            earlier.append((path, lines))
            continue
        for number, ln in lines:
            if not ((m := re.fullmatch(plain_setting, ln)) and m.group(1) != "override_rc"):
                return unknowable(f"{path} line {number}, loaded after the guard, is not a literal setting")
    # Perl keeps the last assignment to a key: files load in name order, the guard file after the earlier ones
    rules = {}
    for path, lines in earlier:
        block = None
        for number, ln in lines:
            data = needrestart_data_line(ln, literal, plain_setting)
            if data is None:
                return unknowable(f"{path} line {number}, loaded before the guard, is not plain data")
            if data[0] == "open":
                block = data[1]
            elif data[0] == "close":
                block = None
            elif data[0] == "entry" and block == "override_rc":
                # the parser that accepted the line also gives its rule, so no delimiter is read one way and kept another.
                # The guard file overwrites only the same Perl key: qr(^<service>) with any delimiter stringifies alike,
                # while the string '^<service>' is another key that stays next to it.
                if not (data[3] and data[1] in ["^" + s for s in NEEDRESTART_GUARD_SERVICES]):
                    rules[("qr" if data[3] else "str", data[1])] = (data[1], data[2], f"{path} line {number}")
    rules.update(guard_rules)
    other_rules = list(rules.values())
    # A service is unguarded when a rule proves it (a readable pattern that matches its unit, a literal value that is
    # not 0) or when a rule might (a pattern Python cannot read, a computed value). The reason names the first such
    # rule only when no proven rule explains every unguarded service.
    unguarded = []
    unproven = None
    for service in NEEDRESTART_GUARD_SERVICES:
        proven, unsure, other_zero = False, None, None
        for pattern, value, where in other_rules:
            if value in zero:
                continue
            try:
                matches = any(re.search(pattern, unit) for unit in NEEDRESTART_GUARD_UNITS[service])
            except re.error:  # it may still match in Perl
                unsure = unsure or f"{where} has a rule pattern the scrape cannot evaluate"
                continue
            if not matches:
                continue
            if value is None or (re.fullmatch(literal, value) and not perl_false(value)):
                proven = True
            elif re.fullmatch(literal, value):  # false in Perl too, but not a zero the guard writes
                other_zero = other_zero or f"{where} sets a zero other than the guard's 0"
            else:
                unsure = unsure or f"{where} sets a computed value the scrape cannot evaluate"
        value, where = last_values.get(service, (None, None))
        if value is None:
            proven = True  # no guard line for it
        elif value not in zero:
            if re.fullmatch(literal, value) and not perl_false(value):
                proven = True
            elif re.fullmatch(literal, value):
                other_zero = other_zero or f"{where} sets {service} to a zero other than the guard's 0"
            else:
                unsure = unsure or f"{where} sets {service} to a computed value the scrape cannot evaluate"
        unsure = unsure or other_zero
        if proven or unsure:
            unguarded.append(service)
            if not proven:
                unproven = unproven or unsure
    return ("partial" if unguarded else "present"), unguarded, unproven


def vloopback_plugin_data_dirs(docker_root_dir):
    # each installed vloopback plugin's DATA_DIR as docker reports it, as a host path seen from here. DATA_DIR
    # is a path inside the plugin: under a bind mount (the v2/v3 plugins mount the host's / at /srv) it is on
    # the host, otherwise it is in the plugin's own rootfs. Read, not guessed: a plugin set to any other dir
    # (by hand, or another release) is found too.
    data_dirs = []
    for plugin in docker_api_get("/plugins") or []:
        if not (plugin.get("Name") or "").startswith(VLOOPBACK_DRIVER_PREFIX):
            continue
        settings = plugin.get("Settings") or {}
        env = dict(entry.split("=", 1) for entry in settings.get("Env") or [] if "=" in entry)
        data_dir = env.get("DATA_DIR") or ""
        if not data_dir.startswith("/"):
            continue
        host_dir, matched = None, -1
        for mount in settings.get("Mounts") or []:
            destination = (mount.get("Destination") or "").rstrip("/")
            source = mount.get("Source")
            if source and (data_dir == destination or data_dir.startswith(destination + "/")) and len(destination) > matched:
                host_dir, matched = source.rstrip("/") + data_dir[len(destination):], len(destination)
        if host_dir is None:
            host_dir = f"{docker_root_dir}/plugins/{plugin.get('Id')}/rootfs{data_dir}"
        # a DATA_DIR the plugin has never written (or a mount source gone from the host) holds no volume
        if os.path.isdir(f"/proc/1/root{host_dir}"):
            data_dirs.append(f"/proc/1/root{host_dir}")
    return data_dirs


def get_vloopback_volume_bytes(docker_root_dir, filler_only=False, sizes=None):
    # disk held by loopback-backed volumes, which /system/df misses entirely: it only accounts for
    # the `local` driver. The plugin keeps one backing file per volume, named after the volume.
    # filler_only: just the volumes a filler create labelled as its own (pass it positionally: the
    # obfuscator renames arguments, not call keywords). sizes: a dict to fill with bytes per volume.
    volumes = (docker_api_get("/volumes") or {}).get("Volumes") or []
    names = [
        volume.get("Name")
        for volume in volumes
        if (volume.get("Driver") or "").startswith(VLOOPBACK_DRIVER_PREFIX)
        and volume.get("Name")
        and "/" not in volume.get("Name")
        and (not filler_only or (volume.get("Labels") or {}).get(FILLER_VOLUME_LABEL_KEY) == FILLER_VOLUME_LABEL_VALUE)
    ]
    if not names:
        return 0

    data_dirs = vloopback_plugin_data_dirs(docker_root_dir)
    if not data_dirs:
        # every volume would be counted as 0 and the breakdown would silently under-report by
        # terabytes; fail like the rest of the docker half so the miss lands in an error key
        raise RuntimeError(f"docker reports no existing vloopback plugin DATA_DIR for {len(names)} volumes")

    total = 0
    mount_points = None
    for name in names:
        for data_dir in data_dirs:
            try:
                # st_blocks, not st_size: a preallocated volume takes its whole declared size on
                # disk while holding nothing, a sparse one takes only what it wrote.
                size = os.stat(os.path.join(data_dir, name)).st_blocks * 512
                total += size
                if sizes is not None:
                    # the pod's share is what its filesystem holds: a preallocated file is its full
                    # size from the start, a sparse one keeps the blocks of deleted data
                    if mount_points is None:
                        mount_points = host_mount_points()
                    used = None
                    for mount in glob.glob(f"/proc/1/root{docker_root_dir}/plugins/*/propagated-mount/{name}"):
                        used = mounted_fs_used_bytes(mount[len("/proc/1/root"):], mount_points)
                        if used is not None:
                            break
                    sizes[name] = size if used is None else used
                break
            except OSError:
                continue
    return total


def host_mount_points():
    # the host's mount points, from its own mount table: os.path.ismount under /proc/1/root resolves the
    # parent with realpath into this container's filesystem, so a host mount reads as a plain dir
    try:
        with open("/proc/1/mountinfo") as mountinfo:
            fields = [line.split() for line in mountinfo]
    except (OSError, ValueError):
        return set()
    # the kernel escapes only space, tab, newline and backslash (as \ooo); backslash last. No lambda
    # or re callback: the obfuscator renames a lambda's body but not its argument (F-5)
    mount_points = set()
    for f in fields:
        if len(f) > 4:
            mount_points.add(f[4].replace("\\040", " ").replace("\\011", "\t").replace("\\012", "\n").replace("\\134", "\\"))
    return mount_points


def mounted_fs_used_bytes(host_path, mount_points):
    # bytes in use on the filesystem mounted at host_path; None when nothing is mounted there (a stopped pod)
    if host_path not in mount_points:
        return None
    try:
        stat = os.statvfs(f"/proc/1/root{host_path}")
    except OSError:
        return None
    return (stat.f_blocks - stat.f_bfree) * stat.f_frsize


def get_dmcrypt_volume_bytes(docker_root_dir, sizes):
    # DAH-5487 dm-crypt pod volumes: `local` volumes of type ext4 over /dev/mapper/lium-<pod id>, which
    # /system/df skips (a volume with mount options). On disk they hold their loop file under lium-crypt.
    total = 0
    mount_points = None
    for volume in (docker_api_get("/volumes") or {}).get("Volumes") or []:
        device = str((volume.get("Options") or {}).get("device") or "")
        match = re.fullmatch(r"/dev/mapper/lium-([0-9a-f-]{36})", device)
        if volume.get("Driver") != "local" or not match or not volume.get("Name"):
            continue
        try:
            size = os.stat(f"/proc/1/root{docker_root_dir}/lium-crypt/{match.group(1)}.img").st_blocks * 512
        except OSError:
            continue
        total += size
        mountpoint = volume.get("Mountpoint")
        if mount_points is None:
            mount_points = host_mount_points()
        used = mounted_fs_used_bytes(mountpoint, mount_points) if mountpoint else None
        sizes[volume["Name"]] = size if used is None else used
    return total


def get_container_log_bytes(docker_root_dir: str) -> int:
    # json logs are NOT in /system/df: `SizeRw` counts the writable layer only, and nothing
    # rotates the logs on an executor. Left out, a chatty renter pod's log reads as the
    # provider's own data (review ask, PR #1245). Blocks actually held, like the volume walk.
    # `*.log*` also catches the rotated `-json.log.1` files a host with log-opts keeps; without
    # them those bytes would read as the provider's data too.
    # No match is a normal answer, not a miss: a host on the journald driver writes no json log.
    total = 0
    for path in glob.glob(f"/proc/1/root{docker_root_dir}/containers/*/*.log*"):
        try:
            total += os.stat(path).st_blocks * 512
        except OSError:
            continue
    return total


def get_host_disk_usage():
    # total/used/free of the filesystem that holds docker's data root — where rented containers,
    # images and volumes land — read through PID 1's root like the walks above. `/` is this
    # container's own overlay: on a host with /var/lib/docker on its own partition it reported the
    # root partition, so a 5 TB docker volume listed as 1.8 TB (ticket-0286, DAH-2771). Without a
    # docker answer, or outside the executor container, `/` stays the measurement.
    try:
        docker_root_dir = (docker_api_get("/info") or {}).get("DockerRootDir") or "/var/lib/docker"
    except Exception:
        docker_root_dir = "/var/lib/docker"
    host_docker_root = f"/proc/1/root{docker_root_dir}"
    if os.path.isdir(host_docker_root):
        return shutil.disk_usage(host_docker_root)
    return shutil.disk_usage("/")


def cache_volume_bytes(df, prefixes):
    # local-driver volumes: /system/df walks each one's _data, so this is what the files really hold
    return sum(
        max(int((volume.get("UsageData") or {}).get("Size") or 0), 0)
        for volume in df.get("Volumes") or []
        if str(volume.get("Name") or "").startswith(prefixes)
    )


# DAH-6981: a local volume's _data is a plain directory on docker's own filesystem, so statvfs reads the whole disk;
# only a walk of its blocks sizes it. Walked only for volumes the containers mount that nothing else sized (that is,
# when /system/df failed), all inside one shared budget; a container whose volume stays unsized is reported as such.
LOCAL_VOLUME_WALK_SECONDS = 20


def local_volume_bytes(path, deadline):
    # blocks held under one volume's directory on this filesystem (like du -x: a DinD volume holds its own overlay
    # mounts), hard links counted once; None past `deadline` (time.monotonic()) or when the walk cannot read it
    try:
        root_dev = os.lstat(path).st_dev
    except OSError:
        return None
    total = 0
    seen = set()
    stack = [path]
    while stack:
        if time.monotonic() > deadline:
            return None
        try:
            entries = os.scandir(stack.pop())
        except FileNotFoundError:
            continue  # removed while walking: holds nothing now
        except OSError:
            return None
        try:
            with entries:
                # lazily, the budget checked per entry: one huge directory cannot run past it
                for entry in entries:
                    if time.monotonic() > deadline:
                        return None
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if st.st_dev != root_dev:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif st.st_nlink > 1:
                        if (st.st_dev, st.st_ino) in seen:
                            continue
                        seen.add((st.st_dev, st.st_ino))
                    total += st.st_blocks * 512
        except OSError:
            return None
    return total


def is_pod_disk_volume(mount):
    # a volume that holds the pod's data on this node's disk: the `local` driver (plain and dm-crypt) or vloopback.
    # An attached volume (the s3fs plugin at /mnt) or any other external driver is not on this disk: never sized,
    # never required for the pod's size to be complete
    driver = str(mount.get("Driver") or "local")
    return (
        mount.get("Type") == "volume"
        and bool(mount.get("Name"))
        and (driver == "local" or driver.startswith(VLOOPBACK_DRIVER_PREFIX))
    )


def get_docker_disk_usage():
    # what actually filled the disk, split by kind, in kB to match the other hard_disk fields.
    # Each pod's own sizes are read without /system/df: that one call walks every image and local volume and
    # times out on busy rented nodes, and a miss there dropped every pod's size (pod backups failed SIZE_UNKNOWN).
    # Without it only the image, local-volume and aggregate fields go; its reason comes back under docker_df_error.
    docker_root_dir = (docker_api_get("/info") or {}).get("DockerRootDir") or "/var/lib/docker"
    # writable layer per container (all: a stopped pod keeps its disk); docker walks only the containers' own layers
    container_error = None
    try:
        container_list = docker_api_get("/containers/json?all=1&size=1") or []
    except Exception as exc:
        container_error = repr(exc)
        # an older daemon ignores the type filters, so its full /system/df answer still lists the containers
        try:
            container_list = (docker_api_get("/system/df") or {}).get("Containers") or []
            container_error = None
        except Exception:
            container_list = []
    try:
        # images, local volumes and build cache only: the containers are read above
        df = docker_api_get("/system/df?type=image&type=volume&type=build-cache")
        df_error = None
    except Exception as exc:
        df = None
        df_error = repr(exc)
    df_volumes = (df or {}).get("Volumes") or []
    containers = sum(max(int(container.get("SizeRw") or 0), 0) for container in container_list)
    volumes = sum(max(int((volume.get("UsageData") or {}).get("Size") or 0), 0) for volume in df_volumes)
    # A filler's own run volume is preallocated to its full size, but any rental removes the filler
    # and its volume first (a paying pod never shares the node with one), so it reads as free disk:
    # renters were shown half of an idle node's disk. DAH-5260: so does the Engy checkpoint cache
    # (1561 GB on an 8x B300), which a customer create removes when the renter needs the space.
    # The Dolphin cache (~40 GB) stays used.
    engy_cache = cache_volume_bytes(df or {}, ENGY_CACHE_VOLUME_PREFIX)
    filler_run_volumes = get_vloopback_volume_bytes(docker_root_dir, True)
    by_volume = {
        str(volume.get("Name")): max(int((volume.get("UsageData") or {}).get("Size") or 0), 0)
        for volume in df_volumes
        if volume.get("Name")
    }
    volumes += get_vloopback_volume_bytes(docker_root_dir, False, by_volume) - filler_run_volumes
    volumes -= engy_cache
    volumes += get_dmcrypt_volume_bytes(docker_root_dir, by_volume)
    containers += get_container_log_bytes(docker_root_dir)

    # DAH-6981: the local volumes the containers mount that nothing above sized (no /system/df answer) are walked
    # from their own Mountpoint, the pods' volumes only, in one budget
    mounted = {
        str(mount.get("Name"))
        for container in container_list
        for mount in container.get("Mounts") or []
        if is_pod_disk_volume(mount)
    }
    unsized_names = mounted - set(by_volume)
    if unsized_names:
        deadline = time.monotonic() + LOCAL_VOLUME_WALK_SECONDS
        try:
            volume_list = (docker_api_get("/volumes") or {}).get("Volumes") or []
        except Exception:
            # the pods stay listed as unsized; their backups read SIZE_UNKNOWN, never a partial size
            volume_list = []
        for volume in volume_list:
            if volume.get("Name") in unsized_names and volume.get("Driver") == "local" and volume.get("Mountpoint"):
                size = local_volume_bytes(f"/proc/1/root{volume['Mountpoint']}", deadline)
                if size is not None:
                    by_volume[volume["Name"]] = size

    # DAH-5059: each pod's own share, so the pod page can show used against its limits: the writable
    # layer per container name, plus the anonymous volumes it mounts (a dind image's VOLUME
    # /var/lib/docker has no name the backend knows); named volumes stand alone under their name.
    # DAH-6981: a container with any volume still unsized is listed in unsized_containers, so its backup fails
    # SIZE_UNKNOWN and its page hides the figure; left out of by_container when the missing one is its own.
    by_container = {}
    unsized_containers = []
    for container in container_list:
        name = str((container.get("Names") or [""])[0]).lstrip("/")
        if not name:
            continue
        volume_names = [
            str(mount.get("Name"))
            for mount in container.get("Mounts") or []
            if is_pod_disk_volume(mount)
        ]
        anonymous = [v for v in volume_names if re.fullmatch(r"[0-9a-f]{64}", v)]
        if any(v not in by_volume for v in volume_names):
            unsized_containers.append(name)
        if any(v not in by_volume for v in anonymous):
            continue
        by_container[name] = max(int(container.get("SizeRw") or 0), 0) + sum(by_volume[v] for v in anonymous)

    usage = {
        "hard_disk_by_container": {name: size // 1024 for name, size in by_container.items()},
        "hard_disk_by_volume": {name: size // 1024 for name, size in by_volume.items()},
        "hard_disk_unsized_containers": unsized_containers,
    }
    if df is None:
        # popped by the caller into hard_disk_docker_scrape_error; the aggregates below would under-report
        if container_error:
            usage["docker_df_error"] = f"/system/df: {df_error}; /containers: {container_error}"
        else:
            usage["docker_df_error"] = df_error
        return usage
    if container_error:
        # popped by the caller into hard_disk_docker_scrape_error; the pod sizes are missing, not zero
        usage["docker_df_error"] = f"/containers: {container_error}"
    # BuildCache holds image layers a custom build left behind. Folded into images: unenumerated docker
    # bytes read as the provider's own data downstream.
    build_cache = sum(max(int(record.get("Size") or 0), 0) for record in df.get("BuildCache") or [])
    usage.update({
        "hard_disk_images": (int(df.get("LayersSize") or 0) + build_cache) // 1024,
        "hard_disk_containers": containers // 1024,
        "hard_disk_volumes": volumes // 1024,
        "filler_released_kb": (filler_run_volumes + engy_cache) // 1024,
        # DAH-5045: how far the Engy checkpoint download has got, in GB (10**9 bytes)
        "hard_disk_engy_cache_used_gb": engy_cache // 10**9,
    })
    return usage


def release_filler_cache(hard_disk):
    # DAH-5192: report the filler run volumes and the Engy cache as free disk (a rental removes them), so the
    # listing floor, the disk a renter is offered and the filler fit checks see that space. The Dolphin cache
    # is not in it: it stays used. The key is dropped: not part of the reported block.
    cache_kb = hard_disk.pop("filler_released_kb", 0)
    if not cache_kb or not hard_disk.get("hard_disk_total"):
        return
    used_kb = max(hard_disk["hard_disk_used"] - cache_kb, 0)
    hard_disk["hard_disk_free"] += hard_disk["hard_disk_used"] - used_kb
    hard_disk["hard_disk_used"] = used_kb
    hard_disk["hard_disk_utilization"] = used_kb / hard_disk["hard_disk_total"] * 100


def get_container_cpu_percents(docker_path: str) -> tuple[float, dict[str, float], dict[str, tuple[int, int]]]:
    # per-container CPU in core-percent ("897.45%" = ~9 cores). `stats --no-stream` does its own
    # two-sample delta, one call for all containers. Keyed by the 12-char id stats prints.
    # The host CPU is sampled over the SAME window (reset counter -> stats -> read), because the
    # host-minus-containers attribution is only valid when both sides cover the same seconds —
    # data_cpu's own sample runs seconds later, after the two `docker run` capability tests.
    # `timeout 30` bounds a wedged docker daemon: the signal degrades instead of hanging the
    # whole (fatal) machine scrape.
    psutil.cpu_percent(interval=None)
    result = run_cmd(f'timeout 30 {docker_path} stats --no-stream --format "{{{{.ID}}}}|{{{{.CPUPerc}}}}|{{{{.NetIO}}}}"')
    host_cpu_percent = psutil.cpu_percent(interval=None)
    # An unparsable row means a container whose CPU the window cannot account for — let the
    # ValueError escape so the caller voids the whole CPU signal for this cycle (fail-safe)
    # instead of silently booking that container's load to the provider.
    cpu_percent_by_short_id = {}
    for line in result.strip().splitlines():
        short_id, _, rest = line.partition('|')
        raw_percent = rest.partition('|')[0]
        cpu_percent_by_short_id[short_id.strip()] = float(raw_percent.strip().rstrip('%'))
    return host_cpu_percent, cpu_percent_by_short_id, parse_container_net_io(result)


_DOCKER_SIZE_UNITS = {"B": 1, "kB": 10**3, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "PB": 10**15}


def docker_size_bytes(size_text: str) -> int:
    size_text = size_text.strip()
    number = size_text.rstrip("kKMGTPB")
    return int(float(number) * _DOCKER_SIZE_UNITS[size_text[len(number):]])


def parse_container_net_io(stats_output: str) -> dict[str, tuple[int, int]]:
    # `docker stats` NetIO: "<received> / <sent>" since the container started, in decimal units
    # ("1.23GB / 456MB", 3 significant digits). Keyed by the 12-char id. A row that does not parse
    # is left out: the traffic shown to the provider is informational, it must not void the CPU signal.
    net_io_by_short_id = {}
    for line in stats_output.strip().splitlines():
        fields = line.split('|')
        if len(fields) < 3:
            continue
        received, _, sent = fields[2].partition('/')
        try:
            net_io_by_short_id[fields[0].strip()] = (docker_size_bytes(received), docker_size_bytes(sent))
        except (KeyError, ValueError):
            continue
    return net_io_by_short_id


def get_docker_info(content: bytes):
    data = {
        "docker_version": "",
        "docker_container_id": "",
        "docker_containers": []
    }

    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(content)
        docker_path = temp_file.name

    try:
        run_cmd(f'chmod +x {docker_path}')

        result = run_cmd(f'{docker_path} version --format "{{{{.Client.Version}}}}"')
        data["docker_version"] = result.strip()

        # stats runs BEFORE ps on purpose: a container started between the two calls then
        # appears in ps without a stats row, which voids the CPU attribution for the cycle
        # (fail-safe) instead of silently counting that container's CPU as provider-side.
        try:
            host_cpu_percent, cpu_percents, net_io = get_container_cpu_percents(docker_path)
        except Exception:
            host_cpu_percent, cpu_percents, net_io = None, {}, {}

        result = run_cmd(f'{docker_path} ps --no-trunc --format "{{{{.ID}}}}"')
        container_ids = result.strip().split('\n')

        # A stats row whose container is gone from ps burned CPU inside the sampled window but
        # cannot be listed -- the subtraction would book that CPU to the provider, so the host
        # sample is dropped and the CPU signal voids for this cycle (fail-safe).
        stats_rows_without_a_container = set(cpu_percents) - {
            container_id[:12] for container_id in container_ids
        }
        if host_cpu_percent is not None and not stats_rows_without_a_container:
            data["docker_host_cpu_percent"] = host_cpu_percent

        containers = []
        # the executor is the container this scrape runs in, never another one on its image (the monitor,
        # or a burner); with no such match none is reported, which excuses nothing
        own_pid = str(os.getpid())

        for container_id in container_ids:
            # Get the image ID of the container
            result = run_cmd(f'{docker_path} inspect --format "{{{{.Image}}}}" {container_id}')
            image_id = result.strip()

            # Get the image details. A running container can outlive its image (removed or pruned
            # under it); its digest is then unknown, which excuses nothing, instead of failing the
            # whole scrape and leaving every GPU on the node unverified.
            try:
                result = run_cmd(f'{docker_path}  inspect --format "{{{{json .RepoDigests}}}}" {image_id}')
                repo_digests = json.loads(result.strip())
            except RuntimeError:
                repo_digests = []

            # Get the container name
            result = run_cmd(f'{docker_path} inspect --format "{{{{.Name}}}}" {container_id}')
            container_name = result.strip().lstrip('/')

            digest = None
            if repo_digests:
                digest = repo_digests[0].split('@')[1]
                if repo_digests[0].split('@')[0] == 'daturaai/compute-subnet-executor':
                    # `docker top` lists the container's processes by cgroup, in host pids under the required
                    # `pid: host`; a hostname can name any container, and a daemonized sshd leaves the init's tree
                    try:
                        in_container = own_pid in run_cmd(f'{docker_path} top {container_id} -eo pid').split()[1:]
                    except RuntimeError:
                        in_container = False
                    if in_container:
                        data["docker_container_id"] = container_id

            # the image repository the container runs, which names a Lium filler's workload
            repository = repo_digests[0].split('@')[0] if repo_digests else ''
            container_entry = {
                'each_container_id': container_id,
                'each_digest': digest or '',
                "each_name": container_name,
                'each_repository': repository,
            }
            cpu_percent = cpu_percents.get(container_id[:12])
            if cpu_percent is not None:
                container_entry['each_cpu_percent'] = cpu_percent
            if container_id[:12] in net_io:
                container_entry['each_net_rx_bytes'], container_entry['each_net_tx_bytes'] = net_io[container_id[:12]]
            containers.append(container_entry)

        data["docker_containers"] = containers

    finally:
        os.remove(docker_path)

    return data


def get_md5_checksum_from_path(file_path):
    md5_hash = hashlib.md5()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            md5_hash.update(chunk)

    return md5_hash.hexdigest()


def get_md5_checksum_from_file_content(file_content: bytes):
    md5_hash = hashlib.md5()
    md5_hash.update(file_content)
    return md5_hash.hexdigest()


def get_sha256_checksum_from_file_content(file_content: bytes):
    sha256_hash = hashlib.sha256()
    sha256_hash.update(file_content)
    return sha256_hash.hexdigest()


def get_libnvidia_ml_path():
    try:
        original_path = run_cmd("find /usr -name 'libnvidia-ml.so.1'").strip()
        paths = [p for p in original_path.split('\n') if p]
        for p in paths:
            if 'x86_64' in p or 'lib64' in p:
                return p
        return paths[0] if paths else ''
    except Exception:
        return ''


def get_file_content(path: str):
    with open(path, 'rb') as f:
        content = f.read()

    return content


def get_gpu_processes(pids: set, containers: list[dict]):
    if not pids:
        return []

    processes = []
    for pid in pids:
        try:
            cmd = f'cat /proc/{pid}/cgroup'
            info = run_cmd(cmd).strip()

            # Find the container name by checking if the container ID is in the info
            container_name = None
            # if info == "0::/":
            #     container_name = "executor"
            # else:
            #     for container in containers:
            #         if container['id'] in info:
            #             container_name = container['name']
            #             break
            for container in containers:
                if container['each_container_id'] in info:
                    container_name = container['each_name']
                    break

            # what runs, read only inside our own filler containers: a renter's command line can hold secrets
            cmdline = ""
            if container_name and container_name.startswith("filler_"):
                try:
                    cmdline = run_cmd(f"tr '\\0' ' ' < /proc/{pid}/cmdline").strip()[:512]
                except:
                    pass

            processes.append({
                "processes_pid": pid,
                "processes_info": info,
                "processes_container_name": container_name,
                "processes_cmdline": cmdline
            })
        except:
            pass

    return processes


# literal: the validator's stale-container cleanup removes leftovers by this prefix
CAPABILITY_CHECK_NAME_PREFIX = "lium_capability_check_"


def run_capability_check(command):
    # Named and removed after: `--rm` only fires once the container has run, so a run cut off by its
    # timeout, or refused by the NVIDIA hook at start, used to leave a Created container behind.
    name = f"{CAPABILITY_CHECK_NAME_PREFIX}{os.getpid()}_{os.urandom(3).hex()}"
    try:
        return subprocess.run(
            command[:3] + ["--name", name] + command[3:],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30
        )
    finally:
        run_storage_probe(["docker", "rm", "-f", name], VLOOPBACK_CLEANUP_TIMEOUT_SECONDS)


RENTAL_P2P_MARKER = "LIUM_RENTAL_P2P"


def rental_p2p_output(stdout):
    """The `topo -p2p r` table printed inside the sysbox check container, or None when it printed none."""
    if RENTAL_P2P_MARKER not in stdout:
        return None
    table = stdout.split(RENTAL_P2P_MARKER, 1)[1]
    return table if table.strip() else None


SYSBOX_CHECK_DETAIL_CAP = 500


def check_sysbox_gpu_compatibility() -> tuple[bool, str, str | None]:
    """
    Checks if the system supports running Docker containers with the sysbox-runc runtime
    and NVIDIA GPU access (--gpus all).

    Returns:
        Tuple[bool, str]: A tuple containing a boolean indicating compatibility and a message.
    """
    test_command = COMMANDS["CHECK_SYSBOX_COMPATIBILITY"]

    try:
        result = run_capability_check(test_command)

        if result.returncode == 0:
            return True, "Sysbox runtime supports GPU access.", rental_p2p_output(result.stdout)
        else:
            # docker's own error (unknown runtime, OCI hook failure, ...) so the validator log says why
            detail = (result.stderr or "").strip()[-SYSBOX_CHECK_DETAIL_CAP:]
            message = "Sysbox runtime does not support GPU access."
            return False, f"{message} {detail}" if detail else message, None

    except subprocess.TimeoutExpired:
        return False, "Test command timed out.", None

    except FileNotFoundError:
        return False, "Docker is not installed or not found in PATH.", None

    except Exception as e:
        return False, f"An unexpected error occurred: {e}", None


# ticket-0331 (22 Sep 2026): the `--storage-opt` probe passed on a host where every rental volume failed to
# mount ("setting up ID-mapped mount on path 206/fs"). check_vloopback_volume_ability does what a rental with
# a disk limit does: a vloopback volume (docker_service.create_local_volume) mounted into a container under
# the runtime rentals get on this host, written, read back and removed; nvidia_docker_sysbox_setup.sh runs the
# same test at setup. The verdict goes to the validator's SCRAPE_OK event and changes nothing else.
# The plugin is only read here: the rental path and setup install it.
VLOOPBACK_PLUGIN = VLOOPBACK_DRIVER_PREFIX
VLOOPBACK_PROBE_IMAGE = "daturaai/compute-subnet-executor:latest"
VLOOPBACK_PROBE_TOKEN = "lium-vloopback-ok"
# FileEncryptService.ecrypt_miner_job_files rewrites ":on" to ":off" when VLOOPBACK_SCRAPE_CHECK_ENABLED is false
VLOOPBACK_CHECK_SWITCH = "lium-vloopback-check:on"
# fixed per-step timeouts: four Docker reads and writes and the test container, then the two removals, at most
# 90 s inside the scrape's 300 s job
VLOOPBACK_COMMAND_TIMEOUT_SECONDS = 10
VLOOPBACK_RUN_TIMEOUT_SECONDS = 30
VLOOPBACK_CLEANUP_TIMEOUT_SECONDS = 10
VLOOPBACK_CHECK_NAME_PREFIX = "lium_storage_check_"
STORAGE_PROBE_DETAIL_CAP = 300


def run_storage_probe(command, timeout=VLOOPBACK_COMMAND_TIMEOUT_SECONDS):
    # (exit status, stdout, last stderr line); the exit status is None when the command timed out
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return None, "", f"{' '.join(command[:3])} timed out after {round(timeout)}s"
    stderr_lines = [line for line in (result.stderr or "").splitlines() if line.strip()]
    last_error = stderr_lines[-1][:STORAGE_PROBE_DETAIL_CAP] if stderr_lines else ""
    return result.returncode, (result.stdout or "").strip(), last_error


def remove_storage_check(name):
    # the container first: a `docker run` cut off by its timeout leaves it running with the volume attached.
    # Returns the error of the volume removal, "" once it is gone.
    run_storage_probe(["docker", "rm", "-f", name], VLOOPBACK_CLEANUP_TIMEOUT_SECONDS)
    status, _, error = run_storage_probe(["docker", "volume", "rm", "-f", name], VLOOPBACK_CLEANUP_TIMEOUT_SECONDS)
    return "" if status == 0 else error or "docker volume rm failed"


def vloopback_mount_test(name, runtime):
    # sparse: this runs on every node, and a sparse file only takes the blocks the probe writes
    status, _, error = run_storage_probe(
        ["docker", "volume", "create", "-d", VLOOPBACK_PLUGIN, "-o", "size=1G", "-o", "sparse=true", name]
    )
    if status is None:
        return "fail", "VLOOPBACK_CHECK_TIMEOUT", error
    if status != 0:
        return "fail", "VLOOPBACK_VOLUME_CREATE_FAILED", error

    status, mountpoint, error = run_storage_probe(["docker", "volume", "inspect", "--format", "{{.Mountpoint}}", name])
    if status is None:
        return "fail", "VLOOPBACK_CHECK_TIMEOUT", error
    if not mountpoint.startswith("/"):
        detail = f"docker volume inspect gave Mountpoint {mountpoint!r} {error}".rstrip()
        return "fail", "VLOOPBACK_MOUNTPOINT_NOT_ABSOLUTE", detail

    # a rental runs under sysbox-runc only when the sysbox probe passed (docker_service: payload.is_sysbox)
    runtime_args = ["--runtime=sysbox-runc"] if runtime == "sysbox-runc" else []
    status, output, error = run_storage_probe(
        ["docker", "run", "--rm", "--name", name]
        + runtime_args
        + [
            "-v", f"{name}:/lium-vol",
            VLOOPBACK_PROBE_IMAGE,
            "sh", "-c", f"echo {VLOOPBACK_PROBE_TOKEN} > /lium-vol/probe && cat /lium-vol/probe",
        ],
        VLOOPBACK_RUN_TIMEOUT_SECONDS,
    )
    if status is None:
        return "fail", "VLOOPBACK_CHECK_TIMEOUT", error
    if status != 0 or output.splitlines()[-1:] != [VLOOPBACK_PROBE_TOKEN]:
        return "fail", "VLOOPBACK_MOUNT_FAILED", error or output[-STORAGE_PROBE_DETAIL_CAP:]
    return "pass", "", ""


def check_vloopback_volume_ability(runtime):
    # -> (verdict, reason code, detail); the verdict is "pass", "fail" or "skipped"
    status, docker_root_dir, error = run_storage_probe(["docker", "info", "--format", "{{.DockerRootDir}}"])
    if status is None:
        return "fail", "VLOOPBACK_CHECK_TIMEOUT", error
    if status != 0 or not docker_root_dir.startswith("/"):
        return "fail", "VLOOPBACK_DOCKER_ROOT_UNREADABLE", f"data-root {docker_root_dir!r} {error}".rstrip()

    status, plugin_state, error = run_storage_probe(
        [
            "docker", "plugin", "inspect", "--format",
            "Enabled={{.Enabled}}\n{{range .Settings.Env}}{{println .}}{{end}}",
            VLOOPBACK_PLUGIN,
        ]
    )
    if status is None:
        return "fail", "VLOOPBACK_CHECK_TIMEOUT", error
    if status != 0:
        if "no such plugin" in error.lower() or "not found" in error.lower():
            # the first rental with a disk limit installs it (create_local_volume), and so does setup
            return "skipped", "VLOOPBACK_PLUGIN_ABSENT", error
        return "fail", "VLOOPBACK_PLUGIN_UNREADABLE", error
    plugin_lines = plugin_state.splitlines()
    enabled = plugin_lines[0].partition("Enabled=")[2] if plugin_lines else ""
    if enabled == "false":
        # the first rental with a disk limit enables it (create_local_volume), and so does setup
        return "skipped", "VLOOPBACK_PLUGIN_DISABLED", "docker plugin inspect says Enabled='false'"
    if enabled != "true":
        return "fail", "VLOOPBACK_PLUGIN_UNREADABLE", f"docker plugin inspect says Enabled={enabled!r}"
    data_dir = ""
    for env_line in plugin_lines[1:]:
        if env_line.startswith("DATA_DIR="):
            data_dir = env_line[len("DATA_DIR="):]
    if not data_dir.startswith("/"):
        return "fail", "VLOOPBACK_DATA_DIR_NOT_ABSOLUTE", f"the {VLOOPBACK_PLUGIN} plugin's DATA_DIR is {data_dir!r}"

    name = f"{VLOOPBACK_CHECK_NAME_PREFIX}{os.getpid()}_{os.urandom(3).hex()}"
    try:
        verdict = vloopback_mount_test(name, runtime)
    finally:
        remove_error = remove_storage_check(name)
    if verdict[0] == "pass" and remove_error:
        return "fail", "VLOOPBACK_VOLUME_REMOVE_FAILED", remove_error
    if verdict[0] == "pass":
        loop_device = docker_root_loop_without_dio(docker_root_dir)
        if loop_device:
            return "pass", "DOCKER_ROOT_LOOP_NO_DIO", f"data-root {docker_root_dir} is on {loop_device} with dio=0"
    return verdict


def docker_root_loop_without_dio(docker_root_dir):
    # the loop device under docker's data root when it runs buffered (no direct I/O), else "":
    # heavy container writes then stall Docker itself
    try:
        with open(HOST_MOUNTS_PATH, errors="surrogateescape") as mounts_file:
            mounts_text = mounts_file.read()
    except OSError:
        return ""
    device = block_device_holding(mounts_text, docker_root_dir)
    disk = whole_disk_of(device) if device else ""
    if disk.startswith("loop") and read_sysfs_text(f"{SYS_CLASS_BLOCK_PATH}/{disk}/loop/dio") == "0":
        return disk
    return ""


def vloopback_check_payload(storage_opt_supported, sysbox_supported):
    runtime = "sysbox-runc" if sysbox_supported else "default"
    if not VLOOPBACK_CHECK_SWITCH.endswith(":on"):
        verdict = ("off", "", "")
    elif not storage_opt_supported:
        # without --storage-opt the backend already rents this node without a disk limit
        verdict = ("skipped", "STORAGE_OPT_UNSUPPORTED", "")
    else:
        try:
            verdict = check_vloopback_volume_ability(runtime)
        except Exception as e:
            verdict = ("fail", "VLOOPBACK_CHECK_ERROR", f"{e}"[:STORAGE_PROBE_DETAIL_CAP])
    return {
        "vc_verdict": verdict[0],
        "vc_reason_code": verdict[1],
        "vc_detail": verdict[2],
        "vc_runtime": runtime,
    }


SYSBOX_RUNC_CANDIDATES = ("sysbox-runc", "/usr/bin/sysbox-runc", "/usr/local/bin/sysbox-runc")
SYSBOX_VERSION_PATTERN = re.compile(r"^\s*version:\s*([0-9A-Za-z.+~_-]{1,32})", re.MULTILINE)


# A VM whose CPUID hides the brand string (a TDX guest, some clouds) makes lscpu print "Model name: 06/cf",
# the raw family/model in hex. Intel family 6 ids from arch/x86/include/asm/intel-family.h; the raw id stays
# in the name, so the validator's TDX host check still reads it.
INTEL_FAMILY6_SERVER_CPUS = {
    "8f": "Intel Xeon 4th Gen Scalable (Sapphire Rapids)",
    "cf": "Intel Xeon 5th Gen Scalable (Emerald Rapids)",
    "ad": "Intel Xeon 6 (Granite Rapids)",
    "ae": "Intel Xeon 6 (Granite Rapids-D)",
    "af": "Intel Xeon 6 (Sierra Forest)",
}


def cpu_model_name(lscpu_model: str) -> str:
    raw = re.fullmatch(r"\s*0*([0-9a-fA-F]+)/([0-9a-fA-F]+)\s*", lscpu_model or "")
    if not raw or int(raw.group(1), 16) != 6:
        return lscpu_model
    name = INTEL_FAMILY6_SERVER_CPUS.get(raw.group(2).lower())
    return f"{name}, CPUID {lscpu_model.strip()}" if name else lscpu_model


def get_sysbox_version() -> str | None:
    """The host's `sysbox-runc --version` (e.g. "0.6.4"), telemetry only. None when Sysbox is absent
    or the command fails or cannot run. The absolute paths are tried through PID 1's root, since the
    executor container does not carry the host's binary on its PATH."""
    for candidate in SYSBOX_RUNC_CANDIDATES:
        binary = HOST_ROOT_PREFIX + candidate if candidate.startswith("/") else candidate
        try:
            result = subprocess.run(
                [binary, "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        if result.returncode != 0:
            continue
        match = SYSBOX_VERSION_PATTERN.search(result.stdout)
        if match:
            return match.group(1)
    return None


def check_storage_limit_ability() -> tuple[bool, str]:
    """
    Checks if the system supports limiting the storage size of a container.
    """
    test_command = COMMANDS["CHECK_STORAGE_LIMIT_ABILITY"]

    try:
        result = run_capability_check(test_command)

        if result.returncode == 0:
            return True, "Storage limit is supported."
        else:
            return False, "Storage limit is not supported."

    except subprocess.TimeoutExpired:
        return False, "Test command timed out."

    except Exception as e:
        return False, f"An unexpected error occurred: {e}"


def run_checks_concurrently(checks):
    # Each capability test is a `docker run --gpus all` that takes seconds and shares nothing with
    # the other, so they run side by side instead of one after the other; each keeps its own timeout.
    results = [None] * len(checks)
    threads = [
        threading.Thread(target=store_check_result, args=(check, results, index))
        for index, check in enumerate(checks)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def store_check_result(check, results, index):
    results[index] = check()


NVIDIA_PARAMS_PATH = "/proc/driver/nvidia/params"
BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
PROC_SELF_STATUS_PATH = "/proc/self/status"
NVIDIACTL_PATH = "/dev/nvidiactl"
INFINIBAND_SYSFS_PATH = "/sys/class/infiniband"
# Enough of the GID table to carry both the link-local entries and the IPv4-mapped one. Its index
# is driver-specific - mlx5 puts it at 2-3, Intel irdma at 1 - so consumers must match on the
# IPV4_MAPPED_GID_PREFIX below, never on a position.
GID_TABLE_ENTRIES_READ = 4
IPV4_MAPPED_GID_PREFIX = "0000:0000:0000:0000:0000:ffff:"


class NcuProfilingObservation:
    # Plain class rather than a dataclass/NamedTuple: obfuscator.py only carries the imports on its
    # allowlist into the packaged scrape, so this file must not grow new ones.
    def __init__(self, access: str, scrape_error: str) -> None:
        self.access = access
        self.scrape_error = scrape_error


def check_ncu_profiling_access() -> NcuProfilingObservation:
    # Host driver flag RmProfilingAdminOnly: 0 -> GPU performance counters open to every workload
    # on the host ("unrestricted"), 1 -> admin-only ("restricted"). Anything unreadable stays
    # "unknown" - the backend fails closed on it; never guess a value.
    try:
        with open(NVIDIA_PARAMS_PATH) as params_file:
            params_content = params_file.read()
    except Exception as e:
        return NcuProfilingObservation("unknown", f"Cannot read {NVIDIA_PARAMS_PATH}: {e}")

    match = re.search(r"^RmProfilingAdminOnly:\s*(\d+)\s*$", params_content, re.M)
    if match is None:
        return NcuProfilingObservation(
            "unknown", "RmProfilingAdminOnly not present in nvidia driver params"
        )

    flag_value = match.group(1)
    if flag_value == "0":
        return NcuProfilingObservation("unrestricted", "")
    if flag_value == "1":
        return NcuProfilingObservation("restricted", "")
    return NcuProfilingObservation(
        "unknown", f"Unexpected RmProfilingAdminOnly value: {flag_value}"
    )


class GpuPowerCapProbe:
    # Plain class rather than a dataclass/NamedTuple: obfuscator.py only carries the imports on its
    # allowlist into the packaged scrape, so this file must not grow new ones.
    def __init__(self, cap_eff: str, nvidiactl_owner_uid: int | None, scrape_error: str) -> None:
        self.cap_eff = cap_eff
        self.nvidiactl_owner_uid = nvidiactl_owner_uid
        self.scrape_error = scrape_error


def probe_gpu_power_cap_ability() -> GpuPowerCapProbe:
    # DAH-2704: `nvidia-smi -pl` (the PEARL filler's power cap) exits 4 unless the executor container
    # holds CAP_SYS_ADMIN *and* its root owns /dev/nvidiactl - a sysbox userns maps the device to
    # nobody while keeping every capability, so neither reading alone tells the two apart. Report both
    # raw values and let the backend decide; an unreadable one stays empty/None, never a guess.
    # /proc/self/status is this scrape's own process, which is meaningful only because the scrape and
    # the validator's `nvidia-smi -pl` run in the same SSH context - keep them together.
    scrape_errors: list[str] = []

    cap_eff: str = ""
    try:
        with open(PROC_SELF_STATUS_PATH) as status_file:
            status_content = status_file.read()
        match = re.search(r"^CapEff:\s*([0-9a-fA-F]+)\s*$", status_content, re.M)
        if match is None:
            scrape_errors.append(f"CapEff not present in {PROC_SELF_STATUS_PATH}")
        else:
            cap_eff = match.group(1)
    except Exception as e:
        scrape_errors.append(f"Cannot read {PROC_SELF_STATUS_PATH}: {e}")

    nvidiactl_owner_uid: int | None = None
    try:
        nvidiactl_owner_uid = os.stat(NVIDIACTL_PATH).st_uid
    except Exception as e:
        scrape_errors.append(f"Cannot stat {NVIDIACTL_PATH}: {e}")

    return GpuPowerCapProbe(cap_eff, nvidiactl_owner_uid, "; ".join(scrape_errors))


def get_host_boot_id() -> str:
    # Reboot marker: the profiling flag only changes on a driver reload/reboot, so a changed
    # boot_id tells the backend a stale observation may have flipped (DAH-2182).
    try:
        with open(BOOT_ID_PATH) as boot_id_file:
            return boot_id_file.read().strip()
    except Exception:
        return ""


# The node is listed at the geo of the address the validator connects to; behind a reverse proxy
# that is the proxy's. The backend geolocates the host's own egress address instead (Cloudflare's
# trace echoes the caller's IP). "" when the fetch fails: the backend then keeps the connect address.
# The trace runs where renter pods' traffic leaves: in a short-lived container on the network a
# running pod is on (else the one pods are created on), from the executor's own image so nothing is
# pulled. Never inside a pod itself. When that fails it runs in the host's network namespace (the
# executor has pid: host and is privileged); never in the executor container's own route.
# The name is resolved in the container first, since its resolv.conf may point at docker's
# embedded DNS, which the host namespace cannot reach.
EGRESS_TRACE_HOST = "www.cloudflare.com"
EGRESS_TRACE_PATH = "/cdn-cgi/trace"
EGRESS_TRACE_TIMEOUT_SECONDS = 5
# container start on top of the trace itself
EGRESS_PROBE_START_SECONDS = 20
EGRESS_PROBE_NAME_PREFIX = "lium_egress_probe_"
# the network pods are created on (services/rental_docker_sdk.py RENTAL_NETWORK_NAME)
EGRESS_RENTAL_NETWORK = "lium-rentals"


def get_egress_probe_network():
    # a running pod's network, else the one pods are created on; raises on a pod sharing another
    # container's namespace or none, so the trace falls back to the host
    for container in docker_api_get("/containers/json"):
        if any(name.startswith("/pod_") for name in container.get("Names") or []):
            info = docker_api_get(f"/containers/{container['Id']}/json")
            mode = info["HostConfig"]["NetworkMode"]
            networks = (info.get("NetworkSettings") or {}).get("Networks") or {}
            # a pod is bound to its own bridge by ID (DAH-6737): never probe on a tenant's bridge, the template instead
            if any(name.startswith(f"{EGRESS_RENTAL_NETWORK}-") for name in networks):
                return EGRESS_RENTAL_NETWORK
            if mode in ("default", "bridge"):
                # a legacy pod moved onto another network at start keeps mode "default"
                mode = next(iter((info.get("NetworkSettings") or {}).get("Networks") or {}), "bridge")
            elif not mode or mode == "none" or mode.startswith("container:"):
                raise ValueError(f"pod network mode {mode!r}")
            # a pod's own bridge is that tenant's alone (DAH-6737); the template has the same egress path
            return EGRESS_RENTAL_NETWORK if mode.startswith(f"{EGRESS_RENTAL_NETWORK}-") else mode
    return EGRESS_RENTAL_NETWORK


def get_egress_ip() -> str:
    try:
        trace_addr = socket.getaddrinfo(
            EGRESS_TRACE_HOST, 443, socket.AF_INET, socket.SOCK_STREAM
        )[0][4][0]
        env = {**os.environ}
        env.pop("LD_LIBRARY_PATH", None)
    except Exception:
        return ""
    curl = [
        "curl", "-q", "--noproxy", "*", "-fsS", "--max-time", str(EGRESS_TRACE_TIMEOUT_SECONDS),
        "--resolve", f"{EGRESS_TRACE_HOST}:443:{trace_addr}",
        f"https://{EGRESS_TRACE_HOST}{EGRESS_TRACE_PATH}",
    ]
    commands = []
    probe_name = f"{EGRESS_PROBE_NAME_PREFIX}{os.getpid()}_{os.urandom(3).hex()}"
    try:
        network = get_egress_probe_network()
        image = docker_api_get(f"/containers/{socket.gethostname()}/json")["Image"]
        commands.append(
            ["docker", "run", "--rm", "--name", probe_name, "--network", network, "--entrypoint", "curl", image]
            + curl[1:]
        )
    except Exception:
        pass
    commands.append(["nsenter", "-t", "1", "-n"] + curl)
    for command in commands:
        is_probe = command[0] == "docker"
        try:
            body = subprocess.run(
                command, capture_output=True, text=True, check=True, env=env,
                timeout=EGRESS_TRACE_TIMEOUT_SECONDS + (EGRESS_PROBE_START_SECONDS if is_probe else 5),
            ).stdout[:4096]
        except Exception:
            if is_probe:
                # --rm misses a container whose run was cut off by the timeout
                try:
                    subprocess.run(["docker", "rm", "-f", probe_name], capture_output=True, env=env, timeout=30)
                except Exception:
                    pass
            continue
        for line in body.splitlines():
            if line.startswith("ip="):
                return line[3:].strip()[:64]
    return ""


def read_sysfs_value(path: str) -> str:
    try:
        with open(path) as sysfs_file:
            return sysfs_file.read().strip()
    except Exception:
        return ""


class InfinibandPort:
    # Plain class rather than a dataclass/NamedTuple: obfuscator.py only carries the imports on its
    # allowlist into the packaged scrape, so this file must not grow new ones.
    def __init__(
        self,
        device: str,
        port: str,
        node_guid: str,
        sys_image_guid: str,
        link_layer: str,
        state: str,
        phys_state: str,
        rate: str,
        lid: str,
        sm_lid: str,
        pkey: str,
        gids: list[str],
        driver: str,
    ) -> None:
        self.device = device
        self.port = port
        self.node_guid = node_guid
        self.sys_image_guid = sys_image_guid
        self.link_layer = link_layer
        self.state = state
        self.phys_state = phys_state
        self.rate = rate
        self.lid = lid
        self.sm_lid = sm_lid
        self.pkey = pkey
        self.gids = gids
        self.driver = driver

    def as_payload(self) -> dict[str, str | list[str]]:
        return {
            "ib_device": self.device,
            "ib_port": self.port,
            "ib_node_guid": self.node_guid,
            "ib_sys_image_guid": self.sys_image_guid,
            "ib_link_layer": self.link_layer,
            "ib_state": self.state,
            "ib_phys_state": self.phys_state,
            "ib_rate": self.rate,
            "ib_lid": self.lid,
            "ib_sm_lid": self.sm_lid,
            "ib_pkey": self.pkey,
            "ib_gids": self.gids,
            "ib_driver": self.driver,
        }


def read_driver_name(device_path: str) -> str:
    # The kernel driver behind an RDMA device ("mlx5_core", "efa", ...). AWS EFA reports no
    # Ethernet or InfiniBand link layer, so the driver is the one fact that names it. "" if unreadable.
    try:
        return os.path.basename(os.readlink(f"{device_path}/device/driver"))
    except Exception:
        return ""


def read_infiniband_port(
    device_path: str, node_guid: str, sys_image_guid: str, port_path: str
) -> InfinibandPort:
    # Whole GID table, not just gids/0: every prod port carries the default fe80:: prefix, so the
    # prefix alone identifies nothing. The IPv4-mapped entry is the one that tells two Ethernet
    # ports they share a segment - find it by IPV4_MAPPED_GID_PREFIX, its index moves by driver.
    gids = [read_sysfs_value(f"{port_path}/gids/{index}") for index in range(GID_TABLE_ENTRIES_READ)]
    # POSITIONAL ON PURPOSE: obfuscator.py renames __init__ parameters but leaves keyword names at
    # the call site, so a keyword call raises TypeError in the packaged scrape and nowhere else.
    # That is what made the first prod rollout return an empty list on every host (DAH-2571).
    return InfinibandPort(
        os.path.basename(device_path),
        os.path.basename(port_path),
        node_guid,
        sys_image_guid,
        read_sysfs_value(f"{port_path}/link_layer"),
        read_sysfs_value(f"{port_path}/state"),
        read_sysfs_value(f"{port_path}/phys_state"),
        read_sysfs_value(f"{port_path}/rate"),
        read_sysfs_value(f"{port_path}/lid"),
        read_sysfs_value(f"{port_path}/sm_lid"),
        read_sysfs_value(f"{port_path}/pkeys/0"),
        [gid for gid in gids if gid],
        read_driver_name(device_path),
    )


class InfinibandObservation:
    # Plain class rather than a dataclass/NamedTuple: obfuscator.py only carries the imports on its
    # allowlist into the packaged scrape, so this file must not grow new ones.
    def __init__(self, ports: list[InfinibandPort], scrape_error: str) -> None:
        self.ports = ports
        self.scrape_error = scrape_error


def get_infiniband_ports() -> InfinibandObservation:
    """Every RDMA port the host exposes, as reported by the kernel (DAH-2571).

    Facts only - which ports are usable and which fabric each one sits on. Deciding whether two
    machines are on the same fabric is the backend's job: it needs both hosts, this sees one.

    An empty port list has three different causes and they must stay distinguishable: the host has
    no RDMA hardware, the scrape cannot see the sysfs tree from where it runs, or the walk itself
    failed. Reporting [] for all three is what made the first prod rollout unreadable - every
    executor came back empty, including hosts known to carry 24 mlx5 devices, with no way to tell
    which case it was.
    """
    if not os.path.isdir(INFINIBAND_SYSFS_PATH):
        return InfinibandObservation([], f"{INFINIBAND_SYSFS_PATH} does not exist")

    ports: list[InfinibandPort] = []
    try:
        # os.listdir, not glob: glob swallows EACCES/EIO and returns [], which would be reported as
        # "lists no devices" - the same kind of silent nothing this function exists to stop.
        device_names = sorted(os.listdir(INFINIBAND_SYSFS_PATH))
        for device_name in device_names:
            device_path = f"{INFINIBAND_SYSFS_PATH}/{device_name}"
            node_guid = read_sysfs_value(f"{device_path}/node_guid")
            sys_image_guid = read_sysfs_value(f"{device_path}/sys_image_guid")
            ports_path = f"{device_path}/ports"
            if not os.path.isdir(ports_path):
                continue
            for port_name in sorted(os.listdir(ports_path)):
                ports.append(
                    read_infiniband_port(device_path, node_guid, sys_image_guid, f"{ports_path}/{port_name}")
                )
    except Exception as e:
        # An interconnect reading is never worth failing the whole machine scrape over, but the
        # reason has to travel with the empty result.
        return InfinibandObservation(ports, f"Error walking {INFINIBAND_SYSFS_PATH}: {e}")

    if not device_names:
        return InfinibandObservation([], f"{INFINIBAND_SYSFS_PATH} lists no devices")
    if not ports:
        return InfinibandObservation([], f"{len(device_names)} device(s) present, none exposing a port")
    return InfinibandObservation(ports, "")


# GPU-to-GPU interconnect (DAH-2922). Two "8x H200" listings can differ in whether the cards share
# NVLink and allow peer-to-peer at all; tensor-parallel and FSDP jobs run several times slower on
# PCIe and NCCL does not start where P2P is off. nvidia-smi is the source because it is what a
# renter runs first on the pod, so what the listing says and what the renter sees cannot disagree.
NVIDIA_SMI_TOPO_MATRIX_CMD = "nvidia-smi topo -m"
NVIDIA_SMI_TOPO_P2P_READ_CMD = "nvidia-smi topo -p2p r"
NVIDIA_SMI_NVLINK_STATUS_CMD = "nvidia-smi nvlink -s"
# nvidia-smi's own classes, worst first: SYS crosses the inter-socket link, PIX is one PCIe switch.
PCIE_LINK_CLASSES_WORST_FIRST = ["SYS", "NODE", "PHB", "PXB", "PIX"]
TOPO_GPU_LABEL_PATTERN = r"^GPU\d+$"
TOPO_NVLINK_CELL_PATTERN = r"^NV(\d+)$"
NVLINK_ACTIVE_LINK_PATTERN = r"Link \d+: [\d.]+ GB/s"
NVLINK_GPU_HEADER_PATTERN = r"^GPU \d+:"
# nvidia-smi underlines the topology header with SGR escapes (ESC[4m ... ESC[0m) even when piped, so
# without stripping them the header's first GPU cell never matches and every table parses empty.
TERMINAL_ESCAPE_PATTERN = r"\x1b\[[0-9;]*m"


def parse_topology_matrix(output):
    """The GPU-by-GPU cells of an `nvidia-smi topo -m` or `nvidia-smi topo -p2p r` table.

    Returns (labels, rows): labels in table order ("GPU0", ...), rows[i][j] the cell for
    (labels[i], labels[j]). NIC columns/rows and the affinity columns are dropped so the matrix is
    square; the legend is ignored. ([], []) when the output has no GPU header row.
    """
    header = None
    gpu_columns = []
    labels = []
    rows = []
    for line in output.splitlines():
        line = re.sub(TERMINAL_ESCAPE_PATTERN, "", line)
        cells = [cell.strip() for cell in re.split(r"\t+|\s{2,}", line.rstrip())]
        if header is None:
            if len(cells) > 1 and cells[0] == "" and re.match(TOPO_GPU_LABEL_PATTERN, cells[1]):
                header = cells
                gpu_columns = [index for index, cell in enumerate(cells) if re.match(TOPO_GPU_LABEL_PATTERN, cell)]
            continue
        if not cells or not re.match(TOPO_GPU_LABEL_PATTERN, cells[0]):
            continue
        if len(cells) <= max(gpu_columns):
            continue
        labels.append(cells[0])
        rows.append([cells[index] for index in gpu_columns])
    return labels, rows


def count_active_nvlinks_per_gpu(output):
    """Active NVLink count per GPU block of `nvidia-smi nvlink -s`; [] when no GPU block is listed."""
    counts = []
    for line in output.splitlines():
        if re.match(NVLINK_GPU_HEADER_PATTERN, line.strip()):
            counts.append(0)
        elif counts and re.search(NVLINK_ACTIVE_LINK_PATTERN, line):
            counts[-1] += 1
    return counts


class GpuInterconnectObservation:
    # Plain class rather than a dataclass/NamedTuple: obfuscator.py only carries the imports on its
    # allowlist into the packaged scrape, so this file must not grow new ones.
    def __init__(self, payload, scrape_error):
        self.payload = payload
        self.scrape_error = scrape_error


def summarize_gpu_interconnect(topo_output, p2p_output, nvlink_output):
    """Facts a renter needs from the three nvidia-smi tables, in one flat payload.

    nvlink is True only when EVERY GPU pair is joined by NVLink (what an HGX board looks like); a
    4-GPU box with two NVLink bridges is not "NVLink" for a TP=4 job. p2p is True only when every
    pair reads OK. Both are None when the table is missing or the host has a single GPU.
    """
    labels, rows = parse_topology_matrix(topo_output)
    gpu_count = len(labels)
    gpu_pairs = gpu_count * (gpu_count - 1) // 2
    nvlink_pairs = 0
    nvlink_link_counts = []
    pcie_classes_seen = set()
    for i in range(gpu_count):
        for j in range(i + 1, gpu_count):
            cell = rows[i][j]
            nv_match = re.match(TOPO_NVLINK_CELL_PATTERN, cell)
            if nv_match:
                nvlink_pairs += 1
                nvlink_link_counts.append(int(nv_match.group(1)))
            elif cell in PCIE_LINK_CLASSES_WORST_FIRST:
                pcie_classes_seen.add(cell)

    pcie_class = None
    for candidate in PCIE_LINK_CLASSES_WORST_FIRST:
        if candidate in pcie_classes_seen:
            pcie_class = candidate
            break

    p2p = None
    p2p_pairs = None
    p2p_ok_pairs = None
    if p2p_output is not None:
        p2p_labels, p2p_rows = parse_topology_matrix(p2p_output)
        p2p_count = len(p2p_labels)
        p2p_pairs = p2p_count * (p2p_count - 1) // 2
        p2p_ok_pairs = 0
        for i in range(p2p_count):
            for j in range(i + 1, p2p_count):
                if p2p_rows[i][j] == "OK":
                    p2p_ok_pairs += 1
        if p2p_pairs > 0:
            p2p = p2p_ok_pairs == p2p_pairs

    nvlink_active_links = None
    if nvlink_output is not None:
        active_counts = count_active_nvlinks_per_gpu(nvlink_output)
        if active_counts:
            nvlink_active_links = min(active_counts)

    return {
        "ic_devices": gpu_count,
        "ic_gpu_pairs": gpu_pairs,
        "ic_nvlink": (nvlink_pairs == gpu_pairs) if gpu_pairs > 0 else None,
        "ic_nvlink_pairs": nvlink_pairs,
        "ic_nvlink_links": min(nvlink_link_counts) if nvlink_link_counts else None,
        "ic_nvlink_active_links": nvlink_active_links,
        "ic_pcie_class": pcie_class,
        "ic_p2p": p2p,
        "ic_p2p_pairs": p2p_pairs,
        "ic_p2p_ok_pairs": p2p_ok_pairs,
        "ic_matrix": rows,
    }


def get_gpu_interconnect(rental_p2p=None):
    """Run the three nvidia-smi topology tables and summarize them; never fails the scrape.

    `topo -m` is required - without it there is nothing to report and the reason travels in
    scrape_error. `topo -p2p r` and `nvlink -s` are optional: older drivers and PCIe-only cards exit
    non-zero on them, which is itself the answer, so their fields are None and the error is kept.
    """
    errors = []
    try:
        topo_output = run_cmd(NVIDIA_SMI_TOPO_MATRIX_CMD)
    except Exception as exc:
        return GpuInterconnectObservation(None, f"{NVIDIA_SMI_TOPO_MATRIX_CMD}: {exc!r}"[:400])

    # a sysbox rental can read NS on pairs this scrape container reads OK: list what the rental sees
    p2p_output = rental_p2p
    if p2p_output is None:
        try:
            p2p_output = run_cmd(NVIDIA_SMI_TOPO_P2P_READ_CMD)
        except Exception as exc:
            errors.append(f"{NVIDIA_SMI_TOPO_P2P_READ_CMD}: {exc!r}"[:200])

    nvlink_output = None
    try:
        nvlink_output = run_cmd(NVIDIA_SMI_NVLINK_STATUS_CMD)
    except Exception as exc:
        errors.append(f"{NVIDIA_SMI_NVLINK_STATUS_CMD}: {exc!r}"[:200])

    try:
        payload = summarize_gpu_interconnect(topo_output, p2p_output, nvlink_output)
    except Exception as exc:
        return GpuInterconnectObservation(None, f"parse: {exc!r}"[:400])
    return GpuInterconnectObservation(payload, "; ".join(errors))


# DAH-2928: the host's own view of the disk that holds the containers. The scrape shares the host
# PID namespace (see the /proc/1/root walks above), so /proc/1/mounts is the host mount table.
HOST_MOUNTS_PATH = "/proc/1/mounts"
HOST_ROOT_PREFIX = "/proc/1/root"
# errno values, spelled out because the packaged scrape cannot import errno (obfuscator allowlist)
ERRNO_EIO = 5
ERRNO_ENOSPC = 28
ERRNO_EROFS = 30
ERRNO_EDQUOT = 122
# mount options under which a write to the filesystem fails with EROFS: `ro`, and the `emergency_ro`
# that kernels 6.6+ add (next to a kept `rw`) when ext4 honours errors=remount-ro after an error
READ_ONLY_MOUNT_OPTIONS = frozenset({"ro", "emergency_ro"})


class DiskHealthObservation:
    def __init__(
        self,
        docker_root_dir: str,
        read_only_mounts: list[str],
        write_probe: str,
        write_probe_error: str,
    ) -> None:
        self.docker_root_dir = docker_root_dir
        self.read_only_mounts = read_only_mounts
        self.write_probe = write_probe
        self.write_probe_error = write_probe_error

    def as_payload(self) -> dict:
        return {
            "dh_docker_root_dir": self.docker_root_dir,
            "dh_read_only_mounts": self.read_only_mounts,
            "dh_write_probe_error": self.write_probe_error,
            "dh_write_probe": self.write_probe,
        }


def mounts_holding(mounts_text: str, path: str) -> list[str]:
    """The mount point a write to `path` lands on, when that filesystem is mounted read-only.

    `mounts_text` is /proc/<pid>/mounts. Only the covering mount counts - the longest mount point
    that is `path` or a parent of it, the last line winning when a point is mounted over - because
    a mount above it says nothing about writes below: `ro /` with `rw /var/lib/docker` is a docker
    root that takes writes, and returns []. Read-only is the `ro` option, or `emergency_ro`: since
    kernel 6.6 an ext4 error under errors=remount-ro keeps `rw` in the options and adds
    `emergency_ro` instead. One element or none; a list so the payload shape holds."""
    covering = covering_mount(mounts_text, path)
    if covering is None or not READ_ONLY_MOUNT_OPTIONS & set(covering.options):
        return []
    return [covering.mount_point]


class MountLine:
    # Plain class rather than a dataclass/NamedTuple: obfuscator.py only carries the imports on its
    # allowlist into the packaged scrape, so this file must not grow new ones.
    def __init__(self, source: str, mount_point: str, options: list[str]) -> None:
        self.source = source
        self.mount_point = mount_point
        self.options = options


def covering_mount(mounts_text: str, path: str) -> MountLine | None:
    """The /proc/<pid>/mounts line whose filesystem a write to `path` lands on; None when no line
    covers the path.

    The longest mount point that is `path` or a parent of it, the last line winning when a point
    is mounted over. One rule for both readers of the mount table (`mounts_holding`,
    `block_device_holding`), so the disk that is judged read-only is the disk that is typed."""
    covering: MountLine | None = None
    for line in mounts_text.splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        mount_point = fields[1]
        if path != mount_point and not path.startswith(mount_point.rstrip("/") + "/"):
            continue
        if covering is None or len(mount_point) >= len(covering.mount_point):
            covering = MountLine(fields[0], mount_point, fields[3].split(","))
    return covering


# DAH-3674: the kind of disk under docker's data root, published as `hard_disk.disk_type` on the
# public nodes feed (lium-platform). A reading, not a verdict: nothing scores or gates on it.
SYS_CLASS_BLOCK_PATH = "/sys/class/block"
SYS_DEV_BLOCK_PATH = "/sys/dev/block"
SYS_DMI_ID_PATH = "/sys/class/dmi/id"
SYS_HYPERVISOR_TYPE_PATH = "/sys/hypervisor/type"
PROC_CPUINFO_PATH = "/proc/cpuinfo"
# st_mode's file-type bits and the block-device value, spelled out because the packaged scrape cannot
# import stat (obfuscator allowlist)
ST_MODE_TYPE_MASK = 0o170000
ST_MODE_BLOCK_DEVICE = 0o060000
DISK_TYPE_NVME = "nvme"
DISK_TYPE_SSD = "ssd"
DISK_TYPE_HDD = "hdd"
DISK_TYPE_UNKNOWN = "unknown"
# Devices with no physical disk of their own and nothing under `slaves/` to follow: a loop file,
# a network block device. A device-mapper (LVM / dm-crypt) or md RAID device lands here only when
# sysfs lists no slaves for it; with slaves it is typed by the disks underneath.
UNTYPED_DEVICE_PREFIXES = ("dm-", "md", "loop", "nbd", "rbd", "drbd")
# How many layers of `slaves/` to follow (LVM over LUKS over md RAID is three); sysfs is a tree,
# the cap only bounds a broken one.
STACKED_DEVICE_MAX_DEPTH = 8
# DAH-3746: a virtual disk's `rotational` flag describes the hypervisor's emulated controller, not
# the disk behind it: virtio `vd*` reports 1 whatever backs it (measured on a virtio VM, 19 Sep
# 2026), and QEMU's emulated SATA/SCSI `sda` reported 1 on 34 of 35 checked VMs (QEMU, DigitalOcean,
# 21 Sep 2026) whatever the host's storage is. A VM's disk is unknown, never hdd. Three tells, any
# one enough: the device name (virtio, Xen), the disk's SCSI vendor/model (`QEMU HARDDISK`,
# DigitalOcean's `DO Volume`, VirtualBox, VMware, Hyper-V, EC2/GCE volumes), and the host's DMI
# vendor/product, `/sys/hypervisor/type` (what systemd-detect-virt reads), or the `hypervisor`
# flag in `/proc/cpuinfo` (every x86 hypervisor sets it; a VM whose DMI names no listed vendor
# still reads unknown without it). A bare-metal EC2
# `.metal` instance carries `Amazon EC2` in DMI and reads unknown too - the marker list, not the
# flag, is where that would change.
VIRTUAL_DISK_PREFIXES = ("vd", "xvd")
VIRTUAL_DISK_IDENTITY_MARKERS = (
    "qemu",
    "virtio",
    "0x1af4",  # the virtio PCI vendor id, what a virtio-blk disk's device/vendor reads
    "do volume",
    "vbox",
    "vmware",
    "msft virtual",
    "google persistentdisk",
    "amazon elastic block store",
    "amazon ec2 nvme",
    "xen",
)
VIRTUAL_MACHINE_DMI_MARKERS = (
    "qemu",
    "kvm",
    "bochs",
    "digitalocean",
    "droplet",
    "amazon ec2",
    "google",
    "microsoft corporation",
    "virtual machine",
    "vmware",
    "virtualbox",
    "innotek",
    "xen",
    "openstack",
    "parallels",
    "bhyve",
    "standard pc (",
)


def block_device_holding(mounts_text: str, path: str) -> str | None:
    """The kernel name (`nvme1n1p1`, `sda2`, `dm-0`) of the block device whose filesystem holds
    `path`; None when nothing covers it or the covering mount is not a /dev node (overlay, tmpfs,
    a network filesystem).

    The source is stat'ed through PID 1's root and named by its major:minor in /sys/dev/block, so a
    `/dev/disk/by-uuid/...` or `/dev/mapper/...` link in the mount table reads as the node the kernel
    names it by. stat follows the /proc/1/root magic link in the kernel; a userspace walk
    (os.path.realpath) does not - readlink answers `/` and the walk carries on in this container's
    own /dev, which has the nodes and none of udev's links. When the stat or the sysfs read fails
    (a scrape run outside the executor container, a node sysfs does not list) the name as mounted is
    the reading; a by-uuid link then types as unknown downstream."""
    covering = covering_mount(mounts_text, path)
    if covering is None or not covering.source.startswith("/dev/"):
        return None
    kernel_name = kernel_name_of_device_node(f"{HOST_ROOT_PREFIX}{covering.source}")
    return kernel_name or os.path.basename(covering.source) or None


def kernel_name_of_device_node(node_path: str) -> str | None:
    """The kernel name (`nvme0n1p2`, `dm-3`) of the block device node at `node_path`, or None when
    the path is not a block device or sysfs does not list its major:minor.

    /sys/dev/block/<major>:<minor> is a link into the device's sysfs directory, whose last component
    is the kernel name - the one /sys/class/block indexes by, so `whole_disk_of` can take it from
    here. No udev needed: the node's st_rdev is the device number whatever name it was mounted by."""
    try:
        node_stat = os.stat(node_path)
        if node_stat.st_mode & ST_MODE_TYPE_MASK != ST_MODE_BLOCK_DEVICE:
            return None
        device_number = f"{os.major(node_stat.st_rdev)}:{os.minor(node_stat.st_rdev)}"
        return os.path.basename(os.readlink(f"{SYS_DEV_BLOCK_PATH}/{device_number}")) or None
    except OSError:
        return None


def whole_disk_of(device_name: str) -> str:
    """`nvme0n1p1` -> `nvme0n1`, `sda1` -> `sda`; a whole disk comes back unchanged.

    sysfs says which is which: a partition's `/sys/class/block/<name>` carries a `partition` file
    and resolves into its disk's directory. Read from the kernel rather than parsed off the name,
    because the naming differs per driver (`sda1`, `nvme0n1p1`, `mmcblk0p1`)."""
    device_path = f"{SYS_CLASS_BLOCK_PATH}/{device_name}"
    if not os.path.exists(f"{device_path}/partition"):
        return device_name
    return os.path.basename(os.path.dirname(os.path.realpath(device_path)))


def read_sysfs_text(path: str) -> str:
    """The stripped text of one sysfs attribute, '' when it is missing or unreadable."""
    try:
        with open(path) as attribute_file:
            return attribute_file.read().strip()
    except Exception:
        return ""


def host_is_a_virtual_machine() -> bool:
    """True when the host runs under a hypervisor: its DMI vendor or product names one (QEMU/KVM,
    DigitalOcean, EC2, GCE, Hyper-V, VMware, VirtualBox, Xen, OpenStack, ...), `/sys/hypervisor/type`
    exists (Xen), or `/proc/cpuinfo` carries the `hypervisor` flag (every x86 hypervisor sets it).
    Bare metal names its board maker (Supermicro, Dell, ASUS, Gigabyte) and has neither tell."""
    for attribute in ("sys_vendor", "product_name"):
        dmi_text = read_sysfs_text(f"{SYS_DMI_ID_PATH}/{attribute}").lower()
        if dmi_text and any(marker in dmi_text for marker in VIRTUAL_MACHINE_DMI_MARKERS):
            return True
    if read_sysfs_text(SYS_HYPERVISOR_TYPE_PATH):
        return True
    return _cpuinfo_has_hypervisor_flag()


def _cpuinfo_has_hypervisor_flag() -> bool:
    """True when `/proc/cpuinfo` lists `hypervisor` among the CPU flags."""
    for line in read_sysfs_text(PROC_CPUINFO_PATH).splitlines():
        if line.startswith("flags") or line.startswith("Flags"):
            flags = f" {line.split(':', 1)[-1]} "
            return " hypervisor " in flags
    return False


def disk_is_virtual(disk: str) -> bool:
    """True when a whole disk is a hypervisor's emulated one: named by a paravirtual driver
    (`vd*`, `xvd*`), or its SCSI/ATA `device/vendor` + `device/model` says so (`QEMU HARDDISK`,
    `DO Volume`, `VBOX HARDDISK`, `VMware Virtual disk`, `Msft Virtual Disk`, ...). A real disk
    names its maker and model there (`ATA Samsung SSD 870`, `SEAGATE ST16000NM`)."""
    if disk.startswith(VIRTUAL_DISK_PREFIXES):
        return True
    identity = " ".join(
        read_sysfs_text(f"{SYS_CLASS_BLOCK_PATH}/{disk}/device/{attribute}")
        for attribute in ("vendor", "model")
    ).lower()
    return any(marker in identity for marker in VIRTUAL_DISK_IDENTITY_MARKERS)


def slaves_of(disk: str) -> list[str]:
    """The kernel names under `/sys/class/block/<disk>/slaves/` - the devices a stacked one (LVM,
    dm-crypt, md RAID) is built on; [] for a plain disk or when sysfs has no such directory."""
    try:
        return sorted(os.listdir(f"{SYS_CLASS_BLOCK_PATH}/{disk}/slaves"))
    except Exception:
        return []


def slowest_disk_type(disk_types: list[str]) -> str:
    """The type of a stacked device. Members that resolve to different kinds (hdd vs ssd vs nvme)
    read ``unknown`` — a mixed stack has no single kind. Unknown members are skipped, so a stack is
    unknown when none of its members resolves or when the resolved members differ. One resolved
    kind, repeated, is that kind."""
    known = {disk_type for disk_type in disk_types if disk_type != DISK_TYPE_UNKNOWN}
    if len(known) == 1:
        return known.pop()
    return DISK_TYPE_UNKNOWN


def disk_type_following_slaves(device_name: str, depth: int) -> str:
    """`disk_type_of` for one device, recursing through its slaves; `depth` is how deep this call
    already is in the stack."""
    disk = whole_disk_of(device_name)
    slaves = slaves_of(disk)
    if slaves:
        if depth >= STACKED_DEVICE_MAX_DEPTH:
            return DISK_TYPE_UNKNOWN
        return slowest_disk_type(
            [disk_type_following_slaves(slave, depth + 1) for slave in slaves]
        )
    if disk.startswith(UNTYPED_DEVICE_PREFIXES) or disk_is_virtual(disk):
        return DISK_TYPE_UNKNOWN
    if disk.startswith("nvme"):
        return DISK_TYPE_NVME
    rotational = read_sysfs_text(f"{SYS_CLASS_BLOCK_PATH}/{disk}/queue/rotational")
    if rotational == "0":
        return DISK_TYPE_SSD
    if rotational == "1":
        return DISK_TYPE_HDD
    return DISK_TYPE_UNKNOWN


def disk_type_of(device_name: str | None) -> str:
    """nvme | ssd | hdd | unknown for the physical disk(s) behind a block device name.

    A partition is walked up to its whole disk. A stacked device (LVM / dm-crypt `dm-*`, md RAID
    `md*`) is followed through `slaves/` down to the physical disks: one resolved kind, repeated,
    is that kind; different resolved kinds, or none, is unknown. `nvme*` is NVMe by name; anything
    else is what the kernel's `queue/rotational` flag says: 0 is a solid-state disk, 1 a spinning
    one. A virtual machine's disk, a device with no physical disk behind it (loop, nbd), a missing
    sysfs entry or any other reading is unknown - never a default of one of the three."""
    if not device_name or host_is_a_virtual_machine():
        return DISK_TYPE_UNKNOWN
    return disk_type_following_slaves(device_name, 0)


def get_docker_root_disk_type() -> str:
    """The disk type under docker's data root - the filesystem get_host_disk_usage measures."""
    try:
        docker_root_dir = (docker_api_get("/info") or {}).get("DockerRootDir") or "/var/lib/docker"
    except Exception:
        docker_root_dir = "/var/lib/docker"
    with open(HOST_MOUNTS_PATH) as mounts_file:
        mounts_text = mounts_file.read()
    return disk_type_of(block_device_holding(mounts_text, docker_root_dir))


def write_probe_failure_reason(errno_value) -> str:
    """The reason a write failed because of the disk itself - a container cannot start on any of
    these - or '' when the errno says where the scrape runs from (EACCES, ENOENT), not what the disk
    does. A function, not a module-level dict: obfuscator.py renames a name read inside a function,
    but not one read as a key of a module-level literal."""
    if errno_value == ERRNO_EROFS:
        return "read_only"
    if errno_value == ERRNO_EIO:
        return "io_error"
    if errno_value == ERRNO_ENOSPC:
        return "no_space"
    if errno_value == ERRNO_EDQUOT:
        return "quota"
    return ""


def probe_write(directory: str) -> tuple[str, str]:
    """('ok', '') when a file can be created, written, fsynced and removed under `directory`;
    ('failed', '<reason>: <error>') when the kernel refused because of the disk - read_only (EROFS),
    io_error (EIO), no_space (ENOSPC) or quota (EDQUOT); a container cannot start on any of them;
    ('skipped', error) for anything else (no such directory, no permission from where the scrape runs)."""
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".lium-disk-probe-", dir=directory) as probe:
            probe.write(b"lium disk probe\n")
            probe.flush()
            os.fsync(probe.fileno())
        return "ok", ""
    except OSError as e:
        reason = write_probe_failure_reason(e.errno)
        if reason:
            return "failed", f"{reason}: {e.__class__.__name__}: {e}"
        return "skipped", f"{e.__class__.__name__}: {e}"
    except Exception as e:
        return "skipped", f"{e.__class__.__name__}: {e}"


def get_disk_health() -> DiskHealthObservation:
    """Whether the disk that holds the containers is still taking writes (DAH-2928).

    A renter's file on a pod changed on disk after it was written, with no error reaching the
    container. The scrape reported capacity and usage and nothing about health, so the node kept
    being listed. Two readings: is the docker root's filesystem mounted read-only, and does a write
    to it go through. A docker root that refuses writes is a node that cannot start a container;
    DiskHealthCheck reports it as a warning (no score change) until the reading is proven on live
    executors.
    """
    try:
        docker_root_dir = (docker_api_get("/info") or {}).get("DockerRootDir") or "/var/lib/docker"
    except Exception:
        docker_root_dir = "/var/lib/docker"

    try:
        with open(HOST_MOUNTS_PATH) as mounts_file:
            mounts_text = mounts_file.read()
    except Exception:
        mounts_text = ""
    read_only_mounts = mounts_holding(mounts_text, docker_root_dir)

    host_docker_root = f"{HOST_ROOT_PREFIX}{docker_root_dir}"
    write_probe, write_probe_error = probe_write(
        host_docker_root if os.path.isdir(host_docker_root) else docker_root_dir
    )

    return DiskHealthObservation(docker_root_dir, read_only_mounts, write_probe, write_probe_error)


# Cards whose GPU has no memory of its own and uses the host RAM (DGX Spark): NVML answers Not Supported
# for their memory, and for their power cap.
UNIFIED_MEMORY_GPU_NAMES = ("NVIDIA GB10",)


def read_gpu_memory_mb(handle, name):
    """(total, used) MB of one card. On a unified-memory card the total is the host RAM's and its own
    use cannot be told apart from the host's, so it is None."""
    try:
        memory_info = nvmlDeviceGetMemoryInfo(handle)
    except NVMLError as exc:
        if name not in UNIFIED_MEMORY_GPU_NAMES or exc.value != NVML_ERROR_NOT_SUPPORTED:
            raise
        return psutil.virtual_memory().total // (1024 ** 2), None
    return memory_info.c_nvmlMemory_t_total / (1024 ** 2), memory_info.c_nvmlMemory_t_used / (1024 ** 2)


def read_gpu_details(device_count, gpu_process_ids):
    """The detail rows of every card NVML can read, and the first per-card error (repr) or None."""
    gpu_details = []
    first_error = None
    for i in range(device_count):
        try:
            handle = nvmlDeviceGetHandleByIndex(i)
            cuda_compute_capability = nvmlDeviceGetCudaComputeCapability(handle)
            major = cuda_compute_capability[0]
            minor = cuda_compute_capability[1]

            # Get GPU utilization rates
            utilization = nvmlDeviceGetUtilizationRates(handle)
            name = nvmlDeviceGetName(handle)
            memory_total_mb, memory_used_mb = read_gpu_memory_mb(handle, name)

            gpu_details.append(
                {
                    "gpu.name": name,
                    "gpu.uuid": nvmlDeviceGetUUID(handle),
                    "gpu.capacity": memory_total_mb,  # in MB
                    # Not interchangeable with gpu.memory_utilization below: that one is NVML's
                    # memory-BUS duty cycle, which drops to 0 on a loaded-but-idle GPU.
                    # Reads a few hundred MB above `nvidia-smi memory.used` because NVML v1 counts the
                    # driver-reserved block (measured: 386 MB on an A4000, 728 MB on a B200).
                    "gpu.memory_used_mb": memory_used_mb,  # in MB
                    "gpu.cuda": f"{major}.{minor}",
                    "gpu.power_limit": (
                        safeNvmlValue(lambda: nvmlDeviceGetPowerManagementLimit(handle) / 1000)
                        if name in UNIFIED_MEMORY_GPU_NAMES
                        else nvmlDeviceGetPowerManagementLimit(handle) / 1000
                    ),
                    "gpu.power_default_limit": safeNvmlValue(
                        lambda: nvmlDeviceGetPowerManagementDefaultLimit(handle) / 1000
                    ),
                    # The lowest cap the host accepts (`nvidia-smi -q -d POWER` "Min Power Limit"). A
                    # BIOS/driver clamp near the default (measured 409/450 W on 4090s, 518/575 W on
                    # 5090s) makes `-pl <watts>` settle here instead of at the requested cap, so a
                    # power-cap guard that only knows the stock default reads a false refusal.
                    "gpu.power_min_limit": safeNvmlValue(
                        lambda: nvmlDeviceGetPowerManagementLimitConstraints(handle)[0] / 1000
                    ),
                    "gpu.power_max_limit": safeNvmlValue(
                        lambda: nvmlDeviceGetPowerManagementLimitConstraints(handle)[1] / 1000
                    ),
                    "gpu.graphics_speed": nvmlDeviceGetClockInfo(handle, NVML_CLOCK_GRAPHICS),
                    # DGX Spark (GB10) reports its memory clock as N/A: None instead of dropping the card's row
                    "gpu.memory_speed": (
                        safeNvmlValue(lambda: nvmlDeviceGetClockInfo(handle, NVML_CLOCK_MEM))
                        if name in UNIFIED_MEMORY_GPU_NAMES
                        else nvmlDeviceGetClockInfo(handle, NVML_CLOCK_MEM)
                    ),
                    "gpu.pcie": nvmlDeviceGetCurrPcieLinkWidth(handle),
                    "gpu.speed_pcie": nvmlDeviceGetPcieSpeed(handle),
                    "gpu.utilization": utilization.c_nvmlUtilization_t_gpu,
                    "gpu.memory_utilization": utilization.c_nvmlUtilization_t_memory,
                    # Thermal-throttle readings (GpuThermalThrottleCheck): a card whose cooling failed keeps
                    # its utilisation high while the clock collapses. None on a driver that lacks the call.
                    "gpu.temperature": safeNvmlValue(lambda: nvmlDeviceGetTemperature(handle, NVML_TEMPERATURE_GPU)),
                    "gpu.max_graphics_speed": safeNvmlValue(
                        lambda: nvmlDeviceGetMaxClockInfo(handle, NVML_CLOCK_GRAPHICS)
                    ),
                    "gpu.clocks_event_reasons": safeNvmlValue(lambda: nvmlDeviceGetClocksEventReasons(handle)),
                }
            )

            processes = nvmlDeviceGetComputeRunningProcesses_v2(handle)

            # Collect process IDs
            for proc in processes:
                gpu_process_ids.add(proc.c_nvmlProcessInfo_v2_t_pid)
        except Exception as exc:
            # one hung card (e.g. NVML 999) must not hide the cards after it: skip it, read the rest
            first_error = first_error or repr(exc)
    return gpu_details, first_error


def get_machine_specs():
    """Get Specs of miner machine."""
    data = {}

    if os.environ.get('LD_PRELOAD'):
        return data

    data["data_gpu"] = {"gpu_count": 0, "gpu_details": []}
    gpu_process_ids = set()

    libnvidia_path = get_libnvidia_ml_path()
    if not libnvidia_path:
        return data

    nvmlLib_content = get_file_content(libnvidia_path)
    docker_content = get_file_content("/usr/bin/docker")
    nvidia_smi_content = get_file_content('/usr/bin/nvidia-smi')

    try:
        nvmlInit(nvmlLib_content)

        device_count = nvmlDeviceGetCount()

        data["data_gpu"] = {
            "gpu_count": device_count,
            "gpu_driver": nvmlSystemGetDriverVersion(),
            "gpu_cuda_driver": nvmlSystemGetCudaDriverVersion(),
            "gpu_details": []
        }

        gpu_details, gpu_error = read_gpu_details(device_count, gpu_process_ids)
        data["data_gpu"]["gpu_details"] = gpu_details
        if gpu_error:
            # same field and repr as a whole-scrape NVML failure, so the checks read the NVML code alike
            data["gpu_scrape_error"] = gpu_error

        nvmlShutdown()
    except Exception as exc:
        # print(f'Error getting os specs: {exc}', flush=True)
        data["gpu_scrape_error"] = repr(exc)

        # Scrape the NVIDIA Container Runtime config
        nvidia_cfg_cmd = 'cat /etc/nvidia-container-runtime/config.toml'
        try:
            data["data_nvidia_cfg"] = run_cmd(nvidia_cfg_cmd)
        except Exception as exc:
            data["nvidia_cfg_scrape_error"] = repr(exc)

        # Scrape the Docker Daemon config
        docker_cfg_cmd = 'cat /etc/docker/daemon.json'
        try:
            data["data_docker_cfg"] = run_cmd(docker_cfg_cmd)
        except Exception as exc:
            data["data_docker_cfg_scrape_error"] = repr(exc)

    data["data_docker"] = get_docker_info(docker_content)

    data['data_processes'] = get_gpu_processes(gpu_process_ids, data["data_docker"]["docker_containers"])

    data["data_cpu"] = {"cpu_count": 0, "cpu_model": "", "cpu_clocks": []}
    
    sysbox_check, storage_limit_check = run_checks_concurrently(
        [check_sysbox_gpu_compatibility, check_storage_limit_ability]
    )
    is_supported, log_text, rental_p2p = sysbox_check
    data["data_sysbox_runtime"] = is_supported
    if not is_supported:
        data["data_sysbox_runtime_scrape_error"] = log_text
    data["data_sysbox_version"] = get_sysbox_version()
        
    is_supported, log_text = storage_limit_check
    data["data_storage_limit_supported"] = is_supported
    if not is_supported:
        data["data_storage_limit_scrape_error"] = log_text
    data["data_vloopback_check"] = vloopback_check_payload(is_supported, data["data_sysbox_runtime"])

    ncu_profiling = check_ncu_profiling_access()
    data["data_ncu_profiling_access"] = ncu_profiling.access
    if ncu_profiling.scrape_error:
        data["data_ncu_profiling_scrape_error"] = ncu_profiling.scrape_error
    data["data_boot_id"] = get_host_boot_id()
    data["data_egress_ip"] = get_egress_ip()

    power_cap_probe = probe_gpu_power_cap_ability()
    data["data_container_cap_eff"] = power_cap_probe.cap_eff
    data["data_nvidiactl_owner_uid"] = power_cap_probe.nvidiactl_owner_uid
    if power_cap_probe.scrape_error:
        data["data_power_cap_probe_error"] = power_cap_probe.scrape_error

    infiniband = get_infiniband_ports()
    data["data_infiniband_ports"] = [port.as_payload() for port in infiniband.ports]
    if infiniband.scrape_error:
        data["data_infiniband_scrape_error"] = infiniband.scrape_error

    interconnect = get_gpu_interconnect(rental_p2p)
    data["data_interconnect"] = interconnect.payload
    if interconnect.scrape_error:
        data["data_interconnect_scrape_error"] = interconnect.scrape_error

    try:
        lscpu_output = run_cmd("lscpu")
        data["data_cpu"]["cpu_model"] = cpu_model_name(re.search(r"Model name:\s*(.*)$", lscpu_output, re.M).group(1))
        data["data_cpu"]["cpu_count"] = int(re.search(r"CPU\(s\):\s*(.*)", lscpu_output).group(1))
        data["data_cpu"]["cpu_utilization"] = psutil.cpu_percent(interval=1)
    except Exception as exc:
        # print(f'Error getting cpu specs: {exc}', flush=True)
        data["cpu_scrape_error"] = repr(exc)

    data["data_ram"] = {}
    try:
        # with open("/proc/meminfo") as f:
        #     meminfo = f.read()

        # for name, key in [
        #     ("MemAvailable", "available"),
        #     ("MemFree", "free"),
        #     ("MemTotal", "total"),
        # ]:
        #     data["ram"][key] = int(re.search(rf"^{name}:\s*(\d+)\s+kB$", meminfo, re.M).group(1))
        # data["ram"]["used"] = data["ram"]["total"] - data["ram"]["available"]
        # data['ram']['utilization'] = (data["ram"]["used"] / data["ram"]["total"]) * 100

        mem = psutil.virtual_memory()
        data["data_ram"] = {
            "ram_total": mem.total / 1024,  # in kB
            "ram_free": mem.free / 1024,
            "ram_used": mem.used / 1024,
            "ram_available": mem.available / 1024,
            "ram_utilization": mem.percent
        }
    except Exception as exc:
        # print(f"Error reading /proc/meminfo; Exc: {exc}", file=sys.stderr)
        data["ram_scrape_error"] = repr(exc)

    # DAH-6379: unreadable fields are None with a reason inside; a whole-block failure is reported, never raised
    try:
        data["data_host_memory"] = get_host_memory()
    except Exception as exc:
        data["data_host_memory_scrape_error"] = repr(exc)

    data["data_hard_disk"] = {}
    try:
        disk_usage = get_host_disk_usage()
        data["data_hard_disk"] = {
            "hard_disk_total": disk_usage.total // 1024,  # in kB
            "hard_disk_used": disk_usage.used // 1024,
            "hard_disk_free": disk_usage.free // 1024,
            "hard_disk_utilization": (disk_usage.used / disk_usage.total) * 100
        }
    except Exception as exc:
        # print(f"Error getting disk_usage from shutil: {exc}", file=sys.stderr)
        data["hard_disk_scrape_error"] = repr(exc)

    try:
        data["data_hard_disk"].update(get_docker_disk_usage())
        df_error = data["data_hard_disk"].pop("docker_df_error", None)
        if df_error:
            # the per-pod sizes above stand; only the /system/df aggregates are missing
            data["hard_disk_docker_scrape_error"] = df_error
        release_filler_cache(data["data_hard_disk"])
    except Exception as exc:
        # kept apart from hard_disk_scrape_error: the docker socket is the fragile half, and a
        # node that loses only the breakdown must keep reporting total/used/free.
        data["hard_disk_docker_scrape_error"] = repr(exc)

    try:
        data["data_hard_disk"]["hard_disk_disk_type"] = get_docker_root_disk_type()
    except Exception:
        # a mount table the scrape cannot read is an unknown disk, not a lost hard_disk block
        data["data_hard_disk"]["hard_disk_disk_type"] = DISK_TYPE_UNKNOWN

    try:
        data["data_disk_health"] = get_disk_health().as_payload()
    except Exception as exc:
        data["data_disk_health_scrape_error"] = repr(exc)

    # DAH: the executor's PID namespace mode, read from its own container (hostname = container id).
    # "host" is required: backups read /proc/<rental pid> of the host. Missing key = unknown, never fails.
    try:
        data["data_executor_pid_mode"] = get_executor_pid_mode()
    except Exception as exc:
        data["data_executor_pid_mode_scrape_error"] = repr(exc)

    # DAH: hosts set up before 16 Nov lack the needrestart guard; missing key = unknown, never fails
    try:
        (
            data["data_needrestart_guard"],
            data["data_needrestart_guard_unguarded"],
            data["data_needrestart_guard_reason"],
        ) = get_needrestart_guard()
    except Exception as exc:
        data["data_needrestart_guard_scrape_error"] = repr(exc)

    # DAH-6804: Sysbox hosts only; missing key = not a Sysbox host or unknown, never fails
    if data.get("data_sysbox_version"):
        try:
            data["data_sysbox_layer_reset_version"] = get_sysbox_layer_reset_version()
        except Exception as exc:
            data["data_sysbox_layer_reset_scrape_error"] = repr(exc)

    data["data_os"] = ""
    try:
        data["data_os"] = run_cmd('lsb_release -d | grep -Po "Description:\\s*\\K.*"').strip()
    except Exception as exc:
        # print(f'Error getting os specs: {exc}', flush=True)
        data["os_scrape_error"] = repr(exc)

    # uname reports the host kernel even from inside the container, unlike lsb_release above
    data["data_kernel"] = ""
    try:
        data["data_kernel"] = run_cmd("uname -r").strip()
    except Exception as exc:
        data["kernel_scrape_error"] = repr(exc)

    
    # aarch64 (GB300 Grace) ships a different libnvidia-ml; the validator picks its digest list by this
    # os.uname(), not platform.machine(): the obfuscator renames the bare name `platform` (never its import)
    data["data_machine_arch"] = os.uname().machine

    data["data_network"] = {}

    data["data_md5_checksums"] = {
        "md5_checksums_nvidia_smi": f"{get_md5_checksum_from_file_content(nvidia_smi_content)}:{get_sha256_checksum_from_file_content(nvidia_smi_content)}",
        "md5_checksums_libnvidia_ml": f"{get_md5_checksum_from_file_content(nvmlLib_content)}:{get_sha256_checksum_from_file_content(nvmlLib_content)}",
        "md5_checksums_docker": f"{get_md5_checksum_from_file_content(docker_content)}:{get_sha256_checksum_from_file_content(docker_content)}",
    }

    if not data.get("data_gpu", {}).get("gpu_details", []):
        print(json.dumps({"error": "no_gpu_details", "data": data}))
        sys.exit(1)

    return data


def _encrypt(key: str, payload: str) -> str:
    key_bytes = b64encode(hashlib.sha256(key.encode('utf-8')).digest(), altchars=b"-_")
    return Fernet(key_bytes).encrypt(payload.encode("utf-8")).decode("utf-8")


machine_specs = get_machine_specs()
encryption_key = "".join(machine_specs["data_gpu"]["gpu_details"][0].keys())
encoded_str = _encrypt(encryption_key, json.dumps(machine_specs))
print(encoded_str)

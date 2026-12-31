// Since driver 570, NVENC and NVDEC open the card with the smallest UUID of the whole server. A pod with a part of the
// cards often has no device node for that one, and every encode ends in "unsupported device (2)". Loaded through the
// pod's /etc/ld.so.preload, this drops the cards the pod does not have from the list the driver returns.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef ROOT  // the test brings its own files and driver
#define ROOT ""
#define DRIVER_IOCTL(fd, request, arg) syscall(SYS_ioctl, fd, request, arg)
#endif

struct rm_control {
    uint32_t client, object, command, flags;
    uint64_t params;
    uint32_t params_size, status;
};

#define RM_CONTROL _IOWR('F', 0x2a, struct rm_control)
#define GET_ATTACHED_GPU_IDS 0x201
#define MAX_GPUS 32
#define NO_GPU 0xffffffffu

static int pod_has(uint32_t gpu_id) {
    char text[256];
    unsigned minor;
    int found = 0;

    snprintf(text, sizeof text, ROOT "/proc/driver/nvidia/gpus/%04x:%02x:%02x.0/information", gpu_id >> 16,
             gpu_id >> 8 & 0xff, gpu_id & 0xff);
    FILE *information = fopen(text, "re");
    if (!information) return 0;
    while (fgets(text, sizeof text, information))
        if (sscanf(text, "Device Minor: %u", &minor) == 1) {
            snprintf(text, sizeof text, ROOT "/dev/nvidia%u", minor);
            found = access(text, F_OK) == 0;
            break;
        }
    fclose(information);
    return found;
}

int ioctl(int fd, unsigned long request, ...) {
    va_list args;
    va_start(args, request);
    void *arg = va_arg(args, void *);
    va_end(args);

    int result = DRIVER_IOCTL(fd, request, arg);
    struct rm_control *control = arg;
    // the cast: some callers pass the request as a sign-extended int
    if (result != 0 || (uint32_t)request != RM_CONTROL || control->command != GET_ATTACHED_GPU_IDS ||
        control->status != 0 || control->params_size != MAX_GPUS * sizeof(uint32_t))
        return result;

    uint32_t *ids = (uint32_t *)(uintptr_t)control->params, own[MAX_GPUS];
    int count = 0;
    for (int i = 0; i < MAX_GPUS && ids[i] != NO_GPU; i++)
        if (pod_has(ids[i])) own[count++] = ids[i];
    // none recognised: the driver's own list stays
    for (int i = 0; count && i < MAX_GPUS; i++) ids[i] = i < count ? own[i] : NO_GPU;
    return result;
}

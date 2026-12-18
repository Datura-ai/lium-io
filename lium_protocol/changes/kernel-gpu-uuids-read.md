minor
`ExecutorSpecRequest.kernel_gpu_uuids_read` (optional): the GPU UUIDs the validator's own kernel read (/proc/driver/nvidia) found for the node this cycle, set only from that read and never copied from `specs`. None when no read was made or it failed, or from an older validator.

minor
`ExecutorSpecRequest.gpu_set_moved` (optional): the node moved to a full set of other GPUs in the cycle and passed on them, as `{"previous": [...], "current": [...]}` GPU UUIDs from the validator's own anchor; the backend ends the node's default jobs that started before the report, since they ran on the machine the node left.

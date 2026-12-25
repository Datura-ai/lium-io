minor
`RecheckExecutorRequest.keep_current_gpus` (optional, default false): the provider says the GPUs missing from an idle node were taken out, so the validator verifies the node with the ones it has now under the same executor id. An older validator ignores the field and only rechecks.

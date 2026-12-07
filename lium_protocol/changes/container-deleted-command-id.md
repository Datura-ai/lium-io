minor
`ContainerDeleted.command_id` (optional, default empty): the `ContainerDeleteRequest`'s `command_id`, echoed, as `SshPubKeyAdded` and a delete's `FailedContainerRequest` already do. The backend can then confirm a delete only on the answer to that send, so a delayed or repeated answer to an earlier send cannot confirm a later one. Empty from an older validator.

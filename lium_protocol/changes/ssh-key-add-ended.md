minor
`FailedContainerErrorCodes.SshKeyAddEnded`: an `AddSSkeyFailed` add that can no longer change the pod's keys (nothing ran in the container, its exec exited, or its append deadline passed) and did not install every key; the backend may run a removal at once. `UnknownError` on an add still means the add may yet land.

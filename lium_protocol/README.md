# lium_protocol

The validator↔backend wire, once. Pydantic v2 models for:

- `lium_protocol.validator_to_backend` — every message the validator sends the backend over its WebSocket (`ValidatorMessageType`, 30 types: cycle results and scores, the per-cycle pod-states report, and the answers to container requests).
- `lium_protocol.backend_to_validator` — every message the backend sends down that socket (`BackendMessageType`, 20 types: container lifecycle (with the identity-checked delete on a node a moved pod left), ssh keys, backups, Jupyter, the estimate request, the staging-only forced cycle, the one-node recheck), plus the three typeless replies it sends there (`SOCKET_REPLIES`: `Response`, `RentedMachineResponse`, `RevenuePerGpuTypeResponse` — no `message_type`, told apart by the request the validator is waiting for).
- `lium_protocol.http` — the bodies of the backend HTTP API the validator reads between cycles (`HTTP_MODELS`, 10 bodies).

No application code: nothing here imports the validator or the backend. `PROTOCOL_VERSION` (`2.25.0`) is semver over the wire.

## Using it

```python
from lium_protocol import VALIDATOR_MESSAGES, BACKEND_MESSAGES, ProtocolError

message = VALIDATOR_MESSAGES.parse(raw_text)      # → ContainerCreated | ExecutorSpecRequest | … by message_type
request = BACKEND_MESSAGES.parse(raw_text)        # → ContainerCreateRequest | … ; ProtocolError when it is not one
```

A consumer that wants a stricter type for one message subclasses it and registers the subclass in its own registry; every other type is inherited:

```python
from lium_protocol import Registry, ValidatorMessageType, VALIDATOR_MESSAGES
from lium_protocol.validator_to_backend import ExecutorSpecRequest

class TypedExecutorSpecRequest(ExecutorSpecRequest):
    specs: MachineSpecs | None = None

MY_MESSAGES = Registry(ValidatorMessageType, base=VALIDATOR_MESSAGES)
MY_MESSAGES.register(TypedExecutorSpecRequest)
```

Field types are what a receiver must accept: a field one peer sends and the other ignores is present and optional; a field an older peer omits is optional; unknown keys are ignored, never an error — with one exception, `Response` (the auth reply), which forbids them because the validator's copy does. `ProtocolError.msg` is pydantic's error list without the input, so a refused message never copies its credentials into a log.

## The contract

`snapshots/lium_protocol.v2.json` is the JSON Schema of every model above, committed. `python -m lium_protocol.schema --check` exits 1 with a unified diff when the models no longer match it; CI runs it on every pull request (`.github/workflows/test.yml`, job `protocol`). A wire change is therefore a diff in that file, reviewed as such — regenerate it with `python -m lium_protocol.schema --write` and commit it next to the model change.

Compatibility rules for a change:

- add an optional field or an enum member → minor version bump (`1.0.0` → `1.1.0`, as `FailedContainerRequest.build_log_tail` did);
- make a field required, remove or rename one, change a type → major version bump (the release moves the snapshot to `snapshots/lium_protocol.v<major>.json`).

Consumers pin a tag `lium-protocol-v<PROTOCOL_VERSION>` of this repository.

## Changing the wire, and releasing

A pull request that changes the wire never touches the version. It adds a fragment `lium_protocol/changes/<short-name>.md`: the first line `minor` or `major` (the rules above), then the one-line entry for the version list below. Do not write the coming version number anywhere; nobody knows it until the release. Add the fragment's file name as a line of `neurons/validators/unreleased_protocol_changes` too (the validator tests hold that file equal to `changes/`): the validator image build sees only `neurons/validators`, and its prod build refuses while the file lists an unmarked change, because no backend reads an unreleased change yet. Add ` validator-first` after the name when the prod backend works with a validator that already has the change: every new field the validator sends is optional, and it sends a new message type or code only after a request the prod backend does not make yet. The build does not wait for such a change. Say in the PR why it is safe.

A release is its own pull request: run `python lium_protocol/scripts/release.py`, commit what it changed and open the PR. It takes the highest bump among the fragments, writes the new version to `__init__.py`, `pyproject.toml`, `uv.lock`, this README and the snapshot, adds one line to the version list, deletes the fragments and empties `neurons/validators/unreleased_protocol_changes`. When that PR merges, tag its merge commit:

```bash
git tag lium-protocol-v<version> <merge commit> && git push origin lium-protocol-v<version>
```

CI (`scripts/check_version.py`, job `protocol`) fails a PR that changes `PROTOCOL_VERSION` without deleting a fragment (deleting fragments is what marks a release PR); a release PR that does not set exactly the version its base's fragments call for, that leaves one of them, or that changes the wire; a PR that edits a fragment already on main, adds one `release.py` cannot read, or puts one in a subfolder of `changes/` (only `changes/*.md` is read); and a PR that changes the wire without adding a fragment. The wire is the committed schema snapshot under `lium_protocol/lium_protocol/snapshots/` apart from its `protocol_version` line; CI holds the snapshot equal to the models, so a change that does not alter the snapshot (a comment, a docstring, a refactor) needs no fragment. Locally: `python lium_protocol/scripts/check_version.py $(git merge-base origin/main HEAD)`.

To undo every unreleased wire change at once, `git revert` is enough: a PR that deletes fragments and keeps `PROTOCOL_VERSION` is a withdrawal, and CI passes it when it takes every fragment on main, adds none, and leaves the wire equal to the tag `lium-protocol-v<version>`; `unreleased_protocol_changes` empties with it. To undo one change while others stay unreleased, put its fragment back (`git checkout origin/main -- lium_protocol/changes/<name>.md`) and add a new fragment for the revert itself, with the bump its own wire change calls for; `unreleased_protocol_changes` lists both. The next release then lists both lines.

## Versions

- `1.1.0` — `FailedContainerRequest.build_log_tail` (optional; the last lines a failed custom-Dockerfile build printed) and `FailedContainerRequest.step_detail` (optional; the Docker daemon's reason for a failed volume step, or the dead-transport hint).
- `1.2.0` — `PodStatesReport`, `ExecutorSpecRequest.pod_states` and `FailedContainerErrorCodes.ExecutorUnreachable` (per-cycle pod container states, and "unreachable" told apart from "unknown id").
- `1.3.0` — `RentedPod.ssh_port` and `RentedPod.status` (optional), and the `PodSshUnreachableResponse` HTTP body (the renter-side SSH probe's report).
- `1.4.0` — `ExecutorSpecRequest.pod_ssh` (optional; the cycle's SSH probe of each rented pod, `PodSshObservation`: `pod_id`, `result`, `errno`, `fleet_ok`), `ExecutorSpecRequest.validation_event` (optional; the structured event both peers already sent and read beside the package), and `CouldNotLookCode`, which names the reason codes of a cycle that could not look at the node, the new `EXECUTOR_RESULT_MISSING` among them.
- `1.5.0` — `RentedExecutorsResponse.filler_revenue_by_gpu_config` (optional): per (base model, GPU count), `usd_per_gpu_hour` = filler revenue / filler GPU-hours over the trailing 24 hours, with the `gpu_hours` it covers; the spot-node pay and the secure floor read it. `RentedExecutorsResponse.provider_spot_executor_ids` (optional, default empty): the subset of `spot_executor_ids` whose provider chose the Spot tier, with no demotion, force-spot hotkey, pin or no-incentive rental on it; only these may take spot-node pay, so the backend must send it before spot-node pay pays anyone. The validator's `incentive_formula_version` stays `rental_price_v2`, which now has two terms when `incentive_formula_inputs` carries `unbucketed_share`: the rental term `rental_share × gpu_count × effective_rate / total_rental_cost` plus the unbucketed term `unbucketed_share × gpu_count × floor_top_up_rate / unbucketed_rental_cost`. A floored secure node is paid both; a spot node (`spot_pay: true`) only the unbucketed term, with `floor_top_up_rate` = `effective_rate`.
- `1.6.0` — `RentedExecutorsResponse.executor_owner_hotkeys` (optional, default empty): executor_id → the hotkey the executor is listed under (the pool hotkey for a custodied account, else the miner hotkey of its MinerExecutor row), for every listed executor, rented or not. The validator keys each verified-job record by (miner hotkey, executor_id) and reads this map only to move a record stored under the bare executor_id to the listed hotkey; any other hotkey starts a fresh record.
- `1.7.0` — `RentedExecutorsResponse.provider_email_held_executor_ids` (optional; the nodes the backend keeps unlisted until the provider confirms an e-mail address).
- `1.8.0` — `BackupContainerRequest.exclude_patterns` (optional, default empty): restic `--exclude` patterns for the backup; the default backup of a new pod sends its cache and key paths.
- `1.9.0` — `ContainerWarningCode.DockerInDockerDisabled`: the container was created with its external volume attached, but without nested Docker on this node. A reader that requires nested Docker can refuse the container instead of handing it over without it.
- `1.11.0` — `ContainerCreateRequest.build_context_url` and `ContainerCreateRequest.build_context_sha256` (optional): a gzipped tar the validator downloads and checks against the sha256 (hex), then unpacks as the build context of `dockerfile_content`. A validator that does not take build contexts refuses such a request instead of building without the files.
- `1.12.0` — `RentedExecutorsResponse.renter_hardware_fault_executor_ids` (optional, default empty): the nodes whose rentals drew hardware-fault reports from at least two distinct renters in the backend's report window; the validator owes each a post-rental GPU recheck.
- `1.13.0` — `command_id` (optional, default empty) on every `ServerRequest`; a validator that knows it answers a repeat from the first run instead of running it again.
- `1.14.0` — `command_id` (optional, default empty) on `SshPubKeyAdded` and `FailedContainerRequest`: a validator that knows it echoes the `AddSshPublicKeyRequest`'s `command_id`, so the backend can tell which send an answer confirms.
- `1.15.0` — `RestoreContainerRequest.recovery` (optional, default false): a re-dispatch of a restore that may already be running (after a reconnect or a redelivered create); the validator does not report its dispatch failure. An older validator ignores it.
- `1.17.0` — `RentedExecutorsResponse.maintenance_executor_ids` (optional, default empty): the nodes inside a running provider maintenance window; the validator pays them no incentive from either pool, rented or not. `RentedExecutorsResponse.maintenance_windows_by_executor` (optional, default empty): executor_id → `MaintenanceWindow` (UTC `starting_at`, `expiring_at`, half-open); the validator fails a node with `PROVIDER_MAINTENANCE` when its cycle started inside the window.
- `1.16.0` — `ResetPodGpuRequest` (backend → validator; `local_volume_path` optional, needed for a pod with an encrypted volume) and its answer `PodGpuResetResult` with `GpuResetErrorCode` and `GpuResetOutcome` (a renter resets their pod's GPUs; the validator stops the container, runs `nvidia-smi -r -i` on the pod's GPUs only and starts it again).
- `2.0.0` — `RentedExecutorsResponse.renter_hardware_fault_executor_ids` removed: the validator no longer reads it and the backend never sent it. Both sides ignore unknown keys, so a 1.x peer that still sends or expects it keeps working.
- `2.1.0` — `RentedExecutor.self_rent` and `RentedMachine.self_rent` (optional, default false): a pod on the node has an open rental contracted as a self-rent (the renter is the node's own operator). Separate from `owner_flag`, which keeps its meaning. An older backend omits it, so every rental reads as a third party's, as before.
- `2.4.0` — `LockPodGpuClocksRequest` (backend → validator) and its answer `PodGpuClocksResult` with `GpuClockOutcome`; `GpuResetErrorCode.ClockLockNotSupported` (a renter locks their pod's GPU clocks with `nvidia-smi -i <uuid> -lgc`, clamped to the supported clocks, or resets them with `-rgc`; the pod's delete resets them).
- `1.18.0` — `ContainerCreateRequest.whole_host` (optional): False when the backend rents the pod part of its host. The validator then hands it no host-wide devices even if every GPU the host shows is in the request. An older validator ignores it.
- `2.5.0` — `ResumedCreatesReport` (`pod_ids`): sent once by a validator connector after its start sweep, first on its first authenticated socket; the creates the previous connector was running when it was cut off. The validator stores no create request: the backend sends each listed create again from its own records. The backend fails at once a create it sent before that socket authenticated, still waiting and not listed. An older validator never sends it.
- `2.6.0` — `RecheckExecutorRequest` (backend → validator; `executor_id`): validate one node now, outside the cycle (a provider's "Recheck now" in the portal). A validator that does not list the node ignores it; an older validator ignores the message.
- `2.9.0` — `ContainerWarningCode.HungGpuReset`, `HungGpuNotResetMig`, `HungGpuNotResetNvlinkShared`, `HungGpuNotResetInUse`, `HungGpuNotResetUnsupported` (on `ContainerCreated.warnings`): a reboot or edit found a pod GPU hung and reset it before starting the new container, or could not reset it and says why.
- `2.10.0` — `ExecutorSpecRequest.host_runtime_fault` (optional): this cycle's DinD test container started on the host and its sshd never answered, so the host's container runtime is failing. False for a refused `docker run` or an error on the validator's side; None from an older validator.
- `2.11.0` — `ExecutorSpecRequest.check_started_at` (optional): when an express recheck outside the cycle started. Its `job_batch_id` stays the cycle's, so the uptime and finished-jobs counters do not move; the backend judges the end of a provider maintenance window by this time instead of the cycle's start. None for a cycle's own report and from an older validator.
- `2.13.0` — `ContainerCreated.command_id` (optional, default empty): the `ContainerCreateRequest`'s `command_id`, echoed. `ExecutorRentFinishedRequest.create_command_id` (optional, default empty): the backend names in it the `ContainerCreated.command_id` the receipt answers. It is not `command_id`, which the validator dedupes requests on. The backend applies a success only for the pod's current create; an older one gets its receipt alone. The validator clears only the pending state of the dispatch a receipt names, and the `ResumedCreatesReport` goes once every success replayed ahead of it has its receipt. Empty on either side: as before.
- `2.15.0` — `SshPubKeyRemoved.command_id` (optional, default empty): the `RemoveSshPublicKeysRequest`'s `command_id`, echoed, as `SshPubKeyAdded` does since 1.14.0; a removal's `FailedContainerRequest` echoes it too. The backend confirms a removal only on the answer to that send, so a delayed answer to an earlier send cannot confirm a later one. Empty from an older validator.
- `2.17.0` — `ExecutorSpecRequest.rented_pod_faults` (optional): the rented pods this cycle's pod checks judged, by pod id, each with the host-side fault codes found on it (`RENTED_POD_PROC_FUSE_DISCONNECTED`: sysbox-fs died or restarted under the pod and its `/proc` answers "Transport endpoint is not connected"); `[]` = judged and clean, a pod not listed was not judged. None from an older validator and for a cycle that judged no pod.
- `2.16.0` — `GpuResetErrorCode.GpusLostOnHost`: a renter's GPU reset found the GPUs gone from the host driver (the host GPU listing failed, timed out or came back empty); the provider has to reboot the host. The validator sends it once the backend accepts it; a validator released before that sends `ResetNotSupported` with the same detail for this case.
- `2.18.0` — eleven changes:
  - `RentedExecutorsResponse.fillers_by_executor` (optional, default empty): each executor's active filler runs as `FillerInfo` (`filler_id`, `container_name`, `gpu_count`, optional `error_type`).
  - `GpuResetErrorCode.ResetUnconfirmed`: the reset ran but the clock reset after it gave no answer. Sent only once the backend accepts it.
  - `FailedContainerErrorCodes.PodDownNotHostFault`: a failed edit or reboot left no container of the pod running; the backend stops billing and charges the host nothing.
  - `PodGpuResetResult.pod_stopped` (optional): whether the pod's container was down during the reset; `null` when not known.
  - `ExecutorSpecRequest.rental_held_failures` (optional): a rented node's check failures in the cycle, in check order.
  - `ResetVerifiedJobRequest.unrented_only` (optional, default false) and `ExecutorSpecRequest.idle_checks_passed` (optional): a reset meant for an idle node only, and the idle-only checks that passed.
  - `ExternalVolumeInfo.endpoint` and `ExternalVolumeInfo.region` (optional): a non-AWS S3-compatible store for backup and restore repositories; absent means AWS S3.
  - `RentedExecutorsResponse.executor_configs` (optional, default empty): executor_id → `ExecutorConfig`, whose `tier` (`secure`, `flex` or `spot`) is the tier the validator must pay the node by right now. An older backend omits it, so no node is FLEX. An idle node paid as FLEX adds `flex_midpoint_weight`, `flex_secure_half_rate` and `flex_spot_half_rate` to its `incentive_formula_inputs`.
  - `ContainerDeleted.command_id` (optional, default empty): the `ContainerDeleteRequest`'s `command_id`, echoed, as `SshPubKeyAdded` and a delete's `FailedContainerRequest` already do. Empty from an older validator.
  - `ContainerDeleteOnNodeLeftRequest` (backend → validator) and `FailedContainerErrorCodes.NotTheNodeLeft`: the delete of a moved pod's container on the node it left; the validator removes only the container labelled with this pod and `create_command_id`, and answers anything else `NotTheNodeLeft`. Its `ContainerDeleted` and `FailedContainerRequest` echo the delete's `command_id`.
  - `ContainerCreated.container_id` and `RentedPod.container_id` (optional): the id Docker gave the container a create made, and the id the backend last reported for the pod; the validator checks that the container running under the pod's name is that container. None from an older peer: the pod is known by its name alone, as before.
- `2.19.0` — `RentedPod.gpu_uuids` (optional) and `RentedExecutorsResponse.filler_gpu_uuids_by_executor` (optional, default empty): the GPU UUIDs the backend assigned to each pod, and per executor the GPU UUIDs its active fillers hold (a whole-node filler lists every card). An older backend sends neither.
- `2.20.0` — `ResetPodGpuRequest.answer_until_receipt` (optional, default false) and `GpuResetResultReceipt` (backend → validator; `reset_command_id`): a backend that sets the flag sends the receipt once it has handled the reset's `PodGpuResetResult`, a replay or a late one included. The validator then keeps that reset's finished answer until the receipt or the pod's delete (a node-left delete included) instead of for 900 s, so a resend of the same `command_id` after any outage or validator restart replays the result and never resets the GPUs twice. A flagged request requires a nonempty `command_id` (the answer is kept under it). Without the flag (an older backend): as before. `AwaitedGpuResets` (backend → validator; `reset_command_ids`), sent once on every connect before any resend: the validator drops every answer kept until a receipt whose id is not listed (a reset still running is left to finish), so the answer of a pod now served by another validator does not stay forever. A backend that sends no list changes nothing; an older validator ignores the message.
- `2.21.0` — PodGpuResetResult.stopped_by_reset: true when this reset's own docker stop succeeded, including a reset refused after the stop and before any GPU was reset; false for a container found already stopped.
- `2.22.0` — `ExecutorSpecRequest.sysbox_daemon_down` (optional): the machine scrape of a rented node saw its Sysbox daemons down (the sysbox-runc test refused by sysbox-fs or sysbox-mgr), while `sysbox_runtime` keeps the node's last verified value and the report can still pass. Separate from `host_runtime_fault`, so no billing, refund or penalty read sees it. An older backend ignores the key; an older validator never sends it.
- `2.23.0` — Add optional cleanup targets to RentedExecutorsResponse, cleanup permissions to PodRentalActiveResponse and cleanup_rental_id to PodContainerState.
- `2.24.0` — `ContainerCreated.image_layers` and `ContainerCreated.image_size_bytes` (optional), the same two on `FailedContainerRequest`: the pulled image's layer count and its size on the node's image store, as the validator read them sizing a flatten on a Sysbox full-node rental (sent on a refused create too). None when not read and from older validators. The backend keeps them per image reference so placement leaves room for the one-layer copy a many-layer image needs. `ExecutorSpecRequest.kernel_gpu_uuids_read` (optional): the GPU UUIDs the validator's own kernel read (/proc/driver/nvidia) found for the node this cycle, set only from that read and never copied from `specs`. None when no read was made or it failed, or from an older validator. `PodSshObservation.observed_at` (optional) records when the validator finished each pod's SSH probe in UTC. Older validators omit it. `PodStatesReport.check_started_at` (optional): the same node check start the cycle's `ExecutorSpecRequest.check_started_at` carries, so both reports of one check date the pods the same. None from an older validator.
- `2.25.0` — `CreateDriverHeartbeat` (`pod_id`, `command_id`): sent by a validator connector every command heartbeat while it still drives that create, including during the drain after it hands back the lead. The backend holds a restart sweep's resend of the create while the beats come from the socket that sent it, and resends it only after they stop. An older backend drops the unknown type; an older validator never sends it.
- `1.0.0` — first release.

## Tests

```bash
pip install . pytest "pydantic==2.13.*"   # the renderer CI pins: the snapshot is pydantic's JSON Schema
python -m lium_protocol.schema --check
python -m pytest tests -v
```

`lium_protocol/recorded/*.json` hold one message per wire type, one per socket reply and one per HTTP body, as the peers' models serialise them today. `tests/test_recorded_messages.py` parses each through this package and checks no field is dropped; `neurons/validators/tests/test_protocol_compat.py` parses the same files through the validator's own models (`payload_models`, `vc_protocol`) and requires both views to agree on every recorded field. When a message changes on one side, the recording changes with it and the other side's test says what broke. A change under `lium_protocol/` runs both (`.github/actions/changed-packages`: `lium_protocol/` selects `protocol` and `validators`).

# Cache volumes on a node

A filler keeps its model files in a named docker volume, so the next start on the node does not
download them again. There are three families, and all three obey the same rules:

| Family | Volume name | Holds |
|---|---|---|
| Dolphin | `dphn_cache_*` | Dolphin weights and runtime |
| Engy | `engy_cache_*` | An Engy checkpoint |
| Provider job | `job_cache_<N>gb_<12 hex>` | The cache of a provider's default job |

A rule that treats one family differently from the others is a bug. Change the rule here first,
then the code.

## 1. A cache never takes disk from a renter

- The machine scrape reports every cache volume as free disk. A renter sees the disk as if the
  cache was not there.
- The exception is a cache volume that a container other than a filler mounts. The validator
  cannot remove it, so it stays used.
- A cache volume is never mounted into a customer pod. Single files of it can be: a pod that starts a public model the
  Dolphin weights volume holds gets that model's weights files, each on its own and read-only, under `/lium/model`.
  The rules above stay the same for that volume: when it had to go, the pod downloads the model.
  The mounts keep the volume on the node until the pod ends, so only a pod that has the whole node gets them, and only
  when its volume and its container disk both fit beside it. A new rental's container disk gives way for that, by
  half at most, and has it all when the files go before the pod starts (no start when a one-layer copy of its image
  leaves too little for that). An edited or restarted pod keeps its limit, or
  does without the files.
  The code is `DockerService.find_cached_model` and `_disk_limit_beside_cached_model`.
- The liumd scrape obeys this rule. The older Python scrape (`machine_scrape.py`) is frozen: it
  reports only the Engy cache as free.

## 2. When a node gets a cache

A volume that is already complete on the node is mounted with no check. A download is granted
only when both tests pass, on the free disk the validator reads at that moment:

- **Share or room.** The download is at most 30% of free disk
  (`FILLER_CACHE_MAX_FREE_DISK_SHARE`), or 2000 GB stays free beside it
  (`FILLER_CACHE_MIN_FREE_BESIDE_GB`).
- **Listing floor.** Free disk less the download and the run volume stays above 150 GB
  (`DPHN_CACHE_LISTING_FLOOR_GB` + `DPHN_CACHE_FREE_MARGIN_GB`).

The size of a download comes from the volume name (`..._<N>gb_...`). A Dolphin volume has no size
in its name, so the validator holds the sizes: 476 GB for the weights volume
(`DPHN_WEIGHTS_CACHE_SIZE_GB`) and 14 GB for the runtime volume (`DPHN_RUNTIME_CACHE_SIZE_GB`).
The backend applies the same weights size before it starts a Dolphin filler. A model change moves
both values.

A node that fails a test starts the filler with no cache. The filler then downloads into its own
run volume on each start.

The code is `DockerService.select_affordable_cache_volumes`.

## 3. When a cache goes

- **A rental needs the disk.** The validator removes cache volumes, the Engy cache first and then
  oldest first, until the rental fits. A rental with no ordered disk size removes nothing.
- **The disk gets tight.** A node with no running filler that drops under the listing floor loses
  its caches, except one whose model files a pod mounts (section 1).
- **The filler changes its model.** A start sweeps the older volumes of its own family.

The code is `DockerService.reclaim_dphn_cache_for_rental`, `sweep_stale_cache_volumes` and
`container_cleanup.py`.

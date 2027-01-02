# make e2e            build every image from this checkout, bring the stack up, seed the miner, run every suite, tear down
# make e2e-full       the merge gate (gate.sh): the same with a hard timeout on every step, every suite run even after a
#                     failure, artifacts/summary.md + junit files always — what CI's e2e-gate job runs
# make up / down      keep the stack around while writing a test (README.md)
# Docker-only (dind is privileged): a CI runner, a dev box or a Lium DinD pod — never a laptop that cannot spare it.

SHELL := /bin/bash
.DEFAULT_GOAL := e2e

include stack.env
export

# E2E_GPU=1 hands the host's GPUs to the executor (docker-compose.gpu.yml): the scrape then sees real GPUs and the
# cycle suite expects a verified executor. It comes from the caller's environment — `?=` keeps that value; stack.env
# must not set it (a make variable from the include would override the environment). Unset in CI.
E2E_GPU ?=

ARTIFACTS := $(CURDIR)/artifacts
WAIT_TIMEOUT ?= 300
ifeq ($(E2E_GPU),)
  COMPOSE_FILES := -f docker-compose.e2e.yml
  # the executor host's dockerd (rental containers land there); `seed` loads the host-built pod image onto it
  EXECUTOR_DOCKER := docker -H tcp://127.0.0.1:23750
else
  # GPU host: the executor runs on THIS machine's dockerd (docker-compose.gpu.yml) and is reached at the network gateway;
  # its sshd port is the same E2E_EXECUTOR_SSH_PORT as on the CPU path (stack.env: 2222, not the host's :22)
  COMPOSE_FILES := -f docker-compose.e2e.yml -f docker-compose.gpu.yml
  EXECUTOR_DOCKER := docker
  export E2E_EXECUTOR_IP := 172.30.0.1
endif
COMPOSE := docker compose --env-file stack.env $(COMPOSE_FILES)

# Layer cache: E2E_CACHE=registry (one cache tag per image in E2E_CACHE_REF, a GHCR repository, outside the 10 GB
# Actions cache quota and shared by every branch) or E2E_CACHE=gha (the Actions cache, evicted under pressure and
# scoped to the branch that wrote it; one scope per image so one export does not overwrite another's index).
# ignore-error: a failed export never fails the build.
# fs.read=..: the build contexts read ../neurons and ../datura; buildx refuses them otherwise.
E2E_CACHE ?=
E2E_CACHE_REF ?=
# no tester: it is the validator image plus a small pip install, and its cache upload costs more than it saves
BAKE_IMAGES := dind executor miner validator
ifeq ($(E2E_CACHE),registry)
BAKE_CACHE = $(foreach i,$(BAKE_IMAGES),--set '$(i).cache-from=type=registry,ref=$(E2E_CACHE_REF):$(i)' --set '$(i).cache-to=type=registry,ref=$(E2E_CACHE_REF):$(i),mode=min,ignore-error=true')
POD_CACHE = --cache-from type=registry,ref=$(E2E_CACHE_REF):pod --cache-to type=registry,ref=$(E2E_CACHE_REF):pod,mode=min,ignore-error=true
else
BAKE_CACHE = $(foreach i,$(BAKE_IMAGES),--set '$(i).cache-from=type=$(E2E_CACHE),scope=e2e-$(i)' --set '$(i).cache-to=type=$(E2E_CACHE),scope=e2e-$(i),mode=max,ignore-error=true')
POD_CACHE = --cache-from type=$(E2E_CACHE),scope=e2e-pod --cache-to type=$(E2E_CACHE),scope=e2e-pod,mode=max,ignore-error=true
endif

.PHONY: e2e e2e-full build up seed test logs down

e2e:
	$(MAKE) build
	$(MAKE) up
	$(MAKE) test || { $(MAKE) logs; $(MAKE) down; exit 1; }
	$(MAKE) down

# a new suite = a tests/<name> directory plus a test-<name> target here; gate.sh picks it up by name
e2e-full:
	./gate.sh

build:
ifeq ($(E2E_CACHE),)
	$(COMPOSE) build
	$(COMPOSE) --profile tools build tester
	docker build --progress=plain -t $(E2E_POD_IMAGE) pod
else
	docker buildx bake $(COMPOSE_FILES) --allow=fs.read=.. --load $(BAKE_CACHE)
	docker buildx build --progress=plain --load $(POD_CACHE) -t $(E2E_POD_IMAGE) pod
endif

up:
	$(COMPOSE) up -d --wait --wait-timeout $(WAIT_TIMEOUT)
	$(MAKE) seed

# ready = every healthcheck green (compose --wait above) + the miner knows the executor + the rental image is on the
# executor host's daemon. `seed` is idempotent (ON CONFLICT DO NOTHING; the load replaces the same tag). The pod image
# is built on the host in `build` (cached in CI) and copied in: a build inside dind pulled ubuntu + apt every run.
seed:
	$(COMPOSE) exec -T miner-db psql -qU postgres -d miner -v ON_ERROR_STOP=1 \
	  -v live_uuid=$(E2E_EXECUTOR_UUID) -v live_ip=$(E2E_EXECUTOR_IP) -v dead_uuid=$(E2E_DEAD_EXECUTOR_UUID) -v dead_ip=$(E2E_DEAD_EXECUTOR_IP) \
	  -v port=$(E2E_EXECUTOR_PORT) -v validator=$(E2E_VALIDATOR_HOTKEY) < miner/seed.sql
ifeq ($(E2E_GPU),)
	docker save $(E2E_POD_IMAGE) | $(EXECUTOR_DOCKER) load -q
endif
	# a registry on the executor daemon's loopback (plain HTTP is allowed there) that answers for the pod image
	$(EXECUTOR_DOCKER) start e2e-registry >/dev/null 2>&1 || \
	  $(EXECUTOR_DOCKER) run -d --name e2e-registry -p $(E2E_POD_REGISTRY):5000 registry:2 >/dev/null
	n=0; until $(EXECUTOR_DOCKER) push -q $(E2E_POD_IMAGE); do (( ++n < 30 )) || exit 1; sleep 1; done
	@echo "seeded: 2 executor rows for $(E2E_VALIDATOR_HOTKEY); $(E2E_POD_IMAGE) on the executor host and its registry"

test: test-protocol test-cycle test-rental

# each suite is one `docker compose run` of the tester (validator image + pytest); junit lands in artifacts/
test-%:
	mkdir -p $(ARTIFACTS)
	$(COMPOSE) --profile tools run --rm -T tester pytest tests/$* -v $(if $(PART),-k "$(PART)") --junitxml=/e2e/artifacts/$*-junit.xml

logs:
	mkdir -p $(ARTIFACTS)
	$(COMPOSE) ps -a > $(ARTIFACTS)/compose-ps.txt || true
	$(COMPOSE) logs --no-color --timestamps > $(ARTIFACTS)/compose.log 2>&1 || true
	$(EXECUTOR_DOCKER) ps -a > $(ARTIFACTS)/executor-docker-ps.txt 2>&1 || true

down:
	$(EXECUTOR_DOCKER) rm -f e2e-registry >/dev/null 2>&1 || true
	$(COMPOSE) --profile tools down -v --remove-orphans

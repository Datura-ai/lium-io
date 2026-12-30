from dataclasses import replace

import pytest
from services.task.invalidation import (
    CAPABILITY_RULE,
    CONTAINER_DOWNLOAD_SPEED_RULE,
    PORT_CONNECTIVITY_RULE,
    REGISTRY_PULL_RULE,
    VERIFYX_RULE,
    CycleFacts,
    InvalidationReason,
    NodeState,
    invalidation_reason,
    updated_node_state,
)

UNCHANGED_NODE = NodeState("GPU-a", "1.1.1.1|9000-9100", "boot-1", 100.0, 100.0, 100.0)
MEASURED_AT = 200.0
FACTS = CycleFacts(sysbox_down=False, saved_download_speed=900.0)


@pytest.mark.parametrize("rule", [PORT_CONNECTIVITY_RULE, VERIFYX_RULE, CAPABILITY_RULE])
def test_measurement_stands_while_nothing_changed_after_it(rule):
    assert invalidation_reason(rule, MEASURED_AT, UNCHANGED_NODE, FACTS) is None


@pytest.mark.parametrize(
    ("changed_field", "rule", "expected"),
    [
        ("ports_changed_at", PORT_CONNECTIVITY_RULE, InvalidationReason.PORTS_CHANGED),
        ("gpus_changed_at", PORT_CONNECTIVITY_RULE, InvalidationReason.GPUS_CHANGED),
        ("rebooted_at", PORT_CONNECTIVITY_RULE, None),
        ("gpus_changed_at", VERIFYX_RULE, InvalidationReason.GPUS_CHANGED),
        ("rebooted_at", VERIFYX_RULE, None),
        ("gpus_changed_at", CAPABILITY_RULE, InvalidationReason.GPUS_CHANGED),
        ("rebooted_at", CAPABILITY_RULE, InvalidationReason.NODE_REBOOTED),
        ("rented_network_failed_at", CONTAINER_DOWNLOAD_SPEED_RULE, InvalidationReason.RENTED_NETWORK_FAILED),
        ("gpus_changed_at", CONTAINER_DOWNLOAD_SPEED_RULE, None),
        ("rented_network_failed_at", REGISTRY_PULL_RULE, None),
    ],
)
def test_change_after_the_measurement_voids_only_the_checks_that_name_it(changed_field, rule, expected):
    node = replace(UNCHANGED_NODE, **{changed_field: 300.0})

    assert invalidation_reason(rule, MEASURED_AT, node, FACTS) == expected


def test_measurement_taken_in_the_cycle_that_noticed_the_change_stands():
    node = replace(UNCHANGED_NODE, ports_changed_at=300.0)

    assert invalidation_reason(PORT_CONNECTIVITY_RULE, 300.0, node, FACTS) is None


def test_extra_rules_void_only_their_own_check():
    facts = CycleFacts(sysbox_down=True, saved_download_speed=None)

    assert invalidation_reason(PORT_CONNECTIVITY_RULE, MEASURED_AT, UNCHANGED_NODE, facts) == InvalidationReason.SYSBOX_DOWN
    assert invalidation_reason(VERIFYX_RULE, MEASURED_AT, UNCHANGED_NODE, facts) == InvalidationReason.NO_SAVED_DOWNLOAD_SPEED
    assert invalidation_reason(CAPABILITY_RULE, MEASURED_AT, UNCHANGED_NODE, facts) is None


def test_updated_node_state_moves_only_the_date_of_what_changed():
    node = updated_node_state(
        UNCHANGED_NODE, gpu_uuids="GPU-b", port_setup=UNCHANGED_NODE.port_setup, boot_id="boot-1", now=300.0
    )

    assert node == replace(UNCHANGED_NODE, gpu_uuids="GPU-b", gpus_changed_at=300.0)


def test_node_seen_for_the_first_time_counts_as_changed_now():
    node = updated_node_state(None, gpu_uuids="GPU-a", port_setup="1.1.1.1", boot_id="boot-1", now=300.0)

    assert (node.gpus_changed_at, node.ports_changed_at, node.rebooted_at) == (300.0, 300.0, 300.0)


def test_updated_node_state_keeps_the_rented_network_failure():
    failed_while_rented = replace(UNCHANGED_NODE, rented_network_failed_at=250.0)

    node = updated_node_state(
        failed_while_rented, gpu_uuids="GPU-b", port_setup="1.1.1.1", boot_id="boot-2", now=300.0
    )

    assert node.rented_network_failed_at == 250.0

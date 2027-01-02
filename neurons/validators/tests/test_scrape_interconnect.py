"""DAH-2922: the interconnect block of the scrape in the machine-spec event."""


def test_scrape_ok_event_carries_the_verdict_without_the_matrix() -> None:
    from services.task.checks.machine_spec_scrape import _interconnect_summary

    # Arrange — normalized specs
    specs = {
        "interconnect": {"gpu_count": 8, "nvlink": True, "nvlink_links": 18, "p2p": True, "matrix": [["X"] * 8] * 8},
        "interconnect_scrape_error": "nvidia-smi nvlink -s: RuntimeError('exit 6')",
    }

    # Act
    summary = _interconnect_summary(specs)

    # Assert
    assert summary == {
        "gpu_count": 8,
        "nvlink": True,
        "nvlink_links": 18,
        "p2p": True,
        "scrape_error": "nvidia-smi nvlink -s: RuntimeError('exit 6')",
    }


def test_scrape_ok_event_says_why_when_there_is_no_interconnect() -> None:
    from services.task.checks.machine_spec_scrape import _interconnect_summary

    # Act / Assert — a scrape predating the field says nothing; a failed one says why
    assert _interconnect_summary({}) is None
    assert _interconnect_summary({"interconnect": None, "interconnect_scrape_error": "nvidia-smi topo -m: exit 127"}) == {
        "scrape_error": "nvidia-smi topo -m: exit 127"
    }

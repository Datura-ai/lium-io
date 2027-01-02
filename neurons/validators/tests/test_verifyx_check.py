import logging

import pytest

from neurons.validators.src.services.task.checks.verifyx import VerifyXCheck
from neurons.validators.src.services.task.checks import verifyx as verifyx_module
from neurons.validators.src.services.task.messages import (
    VERIFYX_DEBUG_DOC_URL,
    VerifyXMessages as Msg,
)
from protocol.vc_protocol.compute_requests import NetworkEMA, RentedExecutorsResponse

from tests.helpers import FakeRedis, build_context_config, build_services, build_state


# Mock VerifyX response matching the real VerifyXResponse
class MockVerifyXResponse:
    def __init__(
        self,
        data: dict | None = None,
        error: str | None = None,
        diagnostics: dict | None = None,
    ):
        self.data = data
        self.error = error
        self.diagnostics = diagnostics


# Mock VerifyX service
class DummyVerifyXService:
    def __init__(self, *, success: bool, error_msg: str = "", updated_specs: dict | None = None):
        """
        Args:
            success: Whether verification succeeds
            error_msg: Error message if verification fails
            updated_specs: Additional specs to return (ram, hard_disk, network)
        """
        self.success = success
        self.error_msg = error_msg
        self.updated_specs = updated_specs or {}
        self.called_with: dict | None = None

    async def validate_verifyx_and_process_job(
        self,
        *,
        shell,
        executor_info,
        default_extra: dict,
        machine_spec: dict,
        challenge_config_overrides: dict | None = None,
        run_dir: str | None = None,
        deadline_monotonic: float | None = None,
    ) -> MockVerifyXResponse:
        """Mock method that mimics the real verifyx service."""
        # Track what parameters we were called with
        self.called_with = {
            "shell": shell,
            "executor_info": executor_info,
            "default_extra": default_extra,
            "machine_spec": machine_spec,
            "challenge_config_overrides": challenge_config_overrides,
        }

        if self.success:
            # Return successful response with updated specs
            data = {
                "success": True,
                **self.updated_specs,
            }
            return MockVerifyXResponse(data=data)
        else:
            # Return failure with error
            if self.error_msg:
                return MockVerifyXResponse(error=self.error_msg)
            else:
                data = {"success": False, "errors": "Verification failed"}
                return MockVerifyXResponse(data=data)

@pytest.mark.parametrize(
    "has_specs,verify_success,error_msg,updated_specs,expected_pass,expected_reason",
    [
        # No specs - should fail
        (False, True, "", {}, False, Msg.NO_SPECS.reason),
        # VerifyX succeeds with updated specs
        (
            True,
            True,
            "",
            {"ram": {"total": "64GB"}, "hard_disk": {"total": "1TB"}, "network": {"download_speed": 1000, "upload_speed": 60.0}},
            True,
            Msg.VERIFY_SUCCESS.reason,
        ),
        # VerifyX succeeds without network data → EMA=0 < threshold → fails
        (True, True, "", {}, False, Msg.VERIFY_FAILED_NETWORK_SPEED_TOO_SLOW.reason),
        # VerifyX fails with error message
        (True, False, "Checksum mismatch", {}, False, Msg.VERIFY_FAILED.reason),
        # VerifyX fails with data errors
        (True, False, "", {}, False, Msg.VERIFY_FAILED.reason),
    ],
)
@pytest.mark.asyncio
async def test_verifyx_check(
    has_specs,
    verify_success,
    error_msg,
    updated_specs,
    expected_pass,
    expected_reason,
    context_factory,
):
    # Setup mock service
    verifyx_service = DummyVerifyXService(
        success=verify_success,
        error_msg=error_msg,
        updated_specs=updated_specs,
    )

    services = build_services(verifyx=verifyx_service)
    config = build_context_config()

    # Setup specs
    base_specs = {"gpu": {"count": 2}, "cpu": {"cores": 8}} if has_specs else {}
    state = build_state(specs=base_specs)

    # Create context
    ctx = context_factory(services=services, config=config, state=state)

    # Run the check
    result = await VerifyXCheck().run(ctx)

    # Verify result
    assert result.passed is expected_pass
    assert result.event.reason_code == expected_reason

    # Verify service interactions based on scenario
    if not has_specs:
        # Service should not be called when no specs
        assert verifyx_service.called_with is None
    else:
        # Service should be called
        assert verifyx_service.called_with is not None
        assert verifyx_service.called_with["machine_spec"] == base_specs

        # Verify specs update on success
        if verify_success and "state" in result.updates:
            updated_state = result.updates["state"]
            # Base specs should still be there
            assert updated_state.specs.get("gpu") == base_specs["gpu"]
            assert updated_state.specs.get("cpu") == base_specs["cpu"]
            # Additional specs should be merged if provided
            if "ram" in updated_specs:
                assert updated_state.specs.get("ram") == updated_specs["ram"]
            if "hard_disk" in updated_specs:
                assert updated_state.specs.get("hard_disk") == updated_specs["hard_disk"]
            if "network" in updated_specs:
                # verifyx speeds are stored under their own additive keys (do not overwrite speedtest values)
                assert updated_state.specs["network"].get("verifyx_download_speed") == updated_specs["network"].get("download_speed")
                if updated_specs["network"].get("upload_speed") is not None:
                    assert updated_state.specs["network"].get("verifyx_upload_speed") == updated_specs["network"].get("upload_speed")
                    assert isinstance(updated_state.specs["network"].get("ema_verifyx_upload_speed"), float)


class _VerifyXServiceReturning:
    """Test double that returns a caller-supplied VerifyXResponse."""

    def __init__(self, response: MockVerifyXResponse):
        self._response = response

    async def validate_verifyx_and_process_job(
        self, *, shell, executor_info, default_extra, machine_spec, run_dir=None, deadline_monotonic=None
    ):
        return self._response

    async def kill_remote_verifyx(self, shell, run_dir, default_extra):
        return True


@pytest.mark.parametrize(
    "failure_class,expected_reason",
    [
        ("SSH_TRANSPORT", Msg.VERIFY_FAILED_SSH_TRANSPORT.reason),
        ("EXECUTOR_CRASH", Msg.VERIFY_FAILED_EXECUTOR_CRASH.reason),
        ("EMPTY_RESPONSE", Msg.VERIFY_FAILED_EMPTY_RESPONSE.reason),
        ("CIPHER_REJECTED", Msg.VERIFY_FAILED_CIPHER_REJECTED.reason),
        ("UNKNOWN", Msg.VERIFY_FAILED.reason),
    ],
)
@pytest.mark.asyncio
async def test_verifyx_failure_classes_pick_per_class_template(
    failure_class, expected_reason, context_factory
):
    diagnostics = {
        "failure_class": failure_class,
        "exit_status": 1 if failure_class == "EXECUTOR_CRASH" else 0,
        "stdout_len": 12 if failure_class == "EMPTY_RESPONSE" else 0,
        "stderr_tail": "boom" if failure_class == "EXECUTOR_CRASH" else None,
        "transport_error": (
            "ConnectionLost: timeout" if failure_class == "SSH_TRANSPORT" else None
        ),
    }
    verifyx_service = _VerifyXServiceReturning(
        MockVerifyXResponse(error="failure", diagnostics=diagnostics)
    )
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(specs={"gpu": {"count": 1}})
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == expected_reason
    # Diagnostic keys surfaced into what_we_saw
    assert result.event.what_we_saw["failure_class"] == failure_class
    assert "exit_status" in result.event.what_we_saw
    assert "stdout_len" in result.event.what_we_saw
    assert "stderr_tail" in result.event.what_we_saw
    # help_uri populated on every failure class
    assert result.event.help_uri == VERIFYX_DEBUG_DOC_URL


@pytest.mark.asyncio
async def test_verifyx_failure_without_diagnostics_falls_back_to_generic_template(
    context_factory,
):
    verifyx_service = _VerifyXServiceReturning(
        MockVerifyXResponse(error="opaque failure", diagnostics=None)
    )
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(specs={"gpu": {"count": 1}})
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.VERIFY_FAILED.reason
    # No diagnostic keys when no diagnostics available
    assert "failure_class" not in result.event.what_we_saw
    assert result.event.help_uri == VERIFYX_DEBUG_DOC_URL


def _rented_data_with_ema(executor_uuid: str, *, download: float | None = None, upload: float | None = None) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={},
        banned_guids=[],
        network_ema={
            executor_uuid: NetworkEMA(
                ema_verifyx_download_speed=download,
                ema_verifyx_upload_speed=upload,
            )
        },
    )


@pytest.mark.asyncio
async def test_verifyx_skips_active_filler_and_reuses_prev_ema(context_factory):
    verifyx_service = DummyVerifyXService(
        success=True,
        updated_specs={"network": {"download_speed": 500.0, "upload_speed": 100.0}},
    )
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(
        specs={"gpu": {"count": 1}},
        rented_data=RentedExecutorsResponse(
            executors={},
            banned_guids=[],
            filler_containers_by_executor={"executor-123": "filler_active"},
            network_ema={
                "executor-123": NetworkEMA(
                    ema_verifyx_download_speed=350.0,
                    ema_verifyx_upload_speed=70.0,
                )
            },
        ),
    )
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_SKIPPED.reason
    assert verifyx_service.called_with is None
    network = result.updates["state"].specs["network"]
    assert network["ema_verifyx_download_speed"] == pytest.approx(350.0)
    assert network["ema_verifyx_upload_speed"] == pytest.approx(70.0)
    assert "verifyx_download_speed" not in network


@pytest.mark.asyncio
async def test_verifyx_probes_an_idle_filler_node_after_a_day_of_reuse(context_factory, monkeypatch):
    """DAH-5742: a stored EMA is not reused for more than a day; the clock is in Redis, so a validator restart
    (a fresh process, a fresh check) does not start it again, and it restarts only on a new stored reading."""
    clock, day = [1_000_000.0], 24 * 3600
    monkeypatch.setattr(verifyx_module.time, "time", lambda: clock[0])
    verifyx_service = DummyVerifyXService(
        success=True,
        updated_specs={"network": {"download_speed": 90.0, "upload_speed": 80.0}},
    )
    state = build_state(
        specs={"gpu": {"count": 8}},
        rented_data=RentedExecutorsResponse(
            executors={},
            banned_guids=[],
            filler_containers_by_executor={"executor-123": "filler_active"},
            network_ema={
                "executor-123": NetworkEMA(ema_verifyx_download_speed=182.0, ema_verifyx_upload_speed=161.0)
            },
        ),
    )
    services = build_services(verifyx=verifyx_service)
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    async def reason():
        return (await VerifyXCheck().run(ctx)).event.reason_code

    assert await reason() == Msg.FILLER_SKIPPED.reason
    clock[0] += day - 1
    assert await reason() == Msg.FILLER_SKIPPED.reason and verifyx_service.called_with is None

    # a day of reuse is up: probed once, network only
    clock[0] += 1
    assert await reason() != Msg.FILLER_SKIPPED.reason
    # r4472607210: RAM and disk the filler holds are not tested at full size on the refresh
    assert verifyx_service.called_with["challenge_config_overrides"] == verifyx_module.FILLER_REFRESH_CHALLENGE_CONFIG
    # r4472207526: the backend has not stored a new reading (a failed probe stores none), so it probes again
    verifyx_service.called_with = None
    assert await reason() != Msg.FILLER_SKIPPED.reason and verifyx_service.called_with is not None
    # r4491384333: a renewal that fails after the read still probes a due node
    async def expire_fails(key, seconds):
        raise ConnectionError("Redis timed out")

    monkeypatch.setattr(services.redis, "expire", expire_fails)
    verifyx_service.called_with = None
    assert await reason() != Msg.FILLER_SKIPPED.reason and verifyx_service.called_with is not None
    monkeypatch.undo()
    monkeypatch.setattr(verifyx_module.time, "time", lambda: clock[0])

    # the backend stored the probe's reading: the clock restarts and skipping resumes
    ctx.state.rented_data.network_ema["executor-123"] = NetworkEMA(
        ema_verifyx_download_speed=95.0, ema_verifyx_upload_speed=85.0
    )
    assert await reason() == Msg.FILLER_SKIPPED.reason
    clock[0] += day - 1
    assert await reason() == Msg.FILLER_SKIPPED.reason
    # the mark expires on its own if the node stops being checked
    key = next(k for k in services.redis.store if k.startswith(verifyx_module._FILLER_REUSE_PREFIX))
    assert services.redis.ttl[key] == 7 * day
    # r4491079681: every check renews the expiry, so an active node's mark never lapses into a fresh day of reuse
    services.redis.ttl[key] = 60
    assert await reason() == Msg.FILLER_SKIPPED.reason
    assert services.redis.ttl[key] == 7 * day


@pytest.mark.asyncio
async def test_verifyx_keeps_reusing_the_ema_when_redis_is_down(context_factory):
    """DAH-5742: without the reuse clock the stored EMA is reused, as before; no probe every cycle."""
    verifyx_service = DummyVerifyXService(success=True, updated_specs={"network": {}})
    state = build_state(
        specs={"gpu": {"count": 8}},
        rented_data=RentedExecutorsResponse(
            executors={},
            banned_guids=[],
            filler_containers_by_executor={"executor-123": "filler_active"},
            network_ema={
                "executor-123": NetworkEMA(ema_verifyx_download_speed=182.0, ema_verifyx_upload_speed=161.0)
            },
        ),
    )
    ctx = context_factory(
        services=build_services(verifyx=verifyx_service, redis=FakeRedis(failing=True)),
        config=build_context_config(),
        state=state,
    )

    assert (await VerifyXCheck().run(ctx)).event.reason_code == Msg.FILLER_SKIPPED.reason
    assert verifyx_service.called_with is None


@pytest.mark.asyncio
async def test_verifyx_probes_never_measured_node_under_active_filler(context_factory):
    """A filler that starts before the first stored EMA must not leave the node unmeasured."""
    verifyx_service = DummyVerifyXService(
        success=True,
        updated_specs={"network": {"download_speed": 510.0, "upload_speed": 100.0}},
    )
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(
        specs={"gpu": {"count": 8}},
        rented_data=RentedExecutorsResponse(
            executors={},
            banned_guids=[],
            filler_containers_by_executor={"executor-123": "filler_active"},
            network_ema={},
        ),
    )
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code != Msg.FILLER_SKIPPED.reason
    assert verifyx_service.called_with is not None
    assert verifyx_service.called_with["challenge_config_overrides"] is None
    network = result.updates["state"].specs["network"]
    assert network["ema_verifyx_download_speed"] == pytest.approx(510.0)


def _filler_state(network_ema: dict) -> object:
    return build_state(
        specs={"gpu": {"count": 8}},
        rented_data=RentedExecutorsResponse(
            executors={},
            banned_guids=[],
            filler_containers_by_executor={"executor-123": "filler_active"},
            network_ema=network_ema,
        ),
    )


@pytest.mark.asyncio
async def test_verifyx_remeasures_a_first_sample_ema_under_a_filler(context_factory):
    """Prod 21 Nov 2026 node 7baf9ac3: a filler started minutes after the first sample (135/280 Mbps, cold, single
    stream; siblings on its link read 800-900), and the stored EMA, that one sample alone, was reused for a day."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 820.0, "upload_speed": 310.0}}
    )
    services = build_services(verifyx=verifyx_service)
    ctx = context_factory(services=services, config=build_context_config(), state=_filler_state({}))
    await VerifyXCheck().run(ctx)  # never measured: probed, and the node is marked unseeded

    ctx.state.rented_data.network_ema["executor-123"] = NetworkEMA(
        ema_verifyx_download_speed=135.0, ema_verifyx_upload_speed=280.0
    )
    for _ in range(2):  # measured every cycle while the stored EMA is still the first sample
        verifyx_service.called_with = None
        result = await VerifyXCheck().run(ctx)
        assert result.event.reason_code != Msg.FILLER_SKIPPED.reason
        assert verifyx_service.called_with["challenge_config_overrides"] == (
            verifyx_module.FILLER_REFRESH_CHALLENGE_CONFIG
        )

    # the backend folded a second sample in: reuse starts
    ctx.state.rented_data.network_ema["executor-123"] = NetworkEMA(
        ema_verifyx_download_speed=477.5, ema_verifyx_upload_speed=295.0
    )
    verifyx_service.called_with = None
    assert (await VerifyXCheck().run(ctx)).event.reason_code == Msg.FILLER_SKIPPED.reason
    assert verifyx_service.called_with is None


@pytest.mark.asyncio
async def test_verifyx_settles_each_direction_on_its_own_under_a_filler(context_factory):
    """Review at fd6ec1d: the first cycle stores download 135 and no upload (a failed upload keeps the download). The
    next stores download 477.5 and the first upload 280: the download settled, the upload is still its first sample
    alone, so the node is measured until the upload has advanced too."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 820.0, "upload_speed": 310.0}}
    )
    services = build_services(verifyx=verifyx_service)
    ctx = context_factory(services=services, config=build_context_config(), state=_filler_state({}))
    await VerifyXCheck().run(ctx)  # never measured: probed, both directions marked unseeded

    def stored(download, upload):
        ctx.state.rented_data.network_ema["executor-123"] = NetworkEMA(
            ema_verifyx_download_speed=download, ema_verifyx_upload_speed=upload
        )

    async def skipped() -> bool:
        verifyx_service.called_with = None
        result = await VerifyXCheck().run(ctx)
        return result.event.reason_code == Msg.FILLER_SKIPPED.reason and verifyx_service.called_with is None

    stored(135.0, None)
    assert not await skipped()  # the download's first sample
    stored(477.5, 280.0)
    assert not await skipped()  # the download settled; the upload's first sample
    assert not await skipped()
    stored(477.5, 291.0)
    assert await skipped()  # both advanced: reuse starts


@pytest.mark.asyncio
async def test_verifyx_renews_the_first_sample_mark_on_every_check(context_factory):
    """Review at ab4bd50: a node checked every cycle while its stored EMA stays the first sample must keep its mark
    past the mark's seven days, whether or not the EMA is reusable that cycle; an expired mark would read as settled
    and start a day of reuse on the one sample."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 820.0, "upload_speed": 310.0}}
    )
    services = build_services(verifyx=verifyx_service)
    ctx = context_factory(services=services, config=build_context_config(), state=_filler_state({}))
    await VerifyXCheck().run(ctx)  # never measured: probed, and the node is marked unseeded
    key = next(k for k in services.redis.store if k.startswith(verifyx_module._FIRST_SAMPLE_PREFIX))
    first = NetworkEMA(ema_verifyx_download_speed=135.0, ema_verifyx_upload_speed=280.0)
    ctx.state.rented_data.network_ema["executor-123"] = first
    await VerifyXCheck().run(ctx)  # the first reading is stored in the mark

    for reusable in (True, False, True):
        # the backend held the first sample unchanged; a cycle without the filler cannot reuse it
        ctx.state.rented_data.filler_containers_by_executor = {"executor-123": "filler_active"} if reusable else {}
        services.redis.ttl[key] = 60
        result = await VerifyXCheck().run(ctx)
        assert services.redis.ttl[key] == verifyx_module._FILLER_REUSE_TTL_SECONDS
        assert result.event.reason_code != Msg.FILLER_SKIPPED.reason


@pytest.mark.asyncio
async def test_verifyx_treats_an_ema_rebuilt_after_the_node_was_inactive_as_a_first_sample(context_factory):
    """Review at 98d3377: a node gone inactive is left out of the backend's EMAs, so its next stored EMA is rebuilt
    from one sample. That sample is a first sample again, not the second reading after the old one."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 820.0, "upload_speed": 310.0}}
    )
    services = build_services(verifyx=verifyx_service)
    ctx = context_factory(services=services, config=build_context_config(), state=_filler_state({}))
    await VerifyXCheck().run(ctx)  # never measured: marked unseeded
    emas = ctx.state.rented_data.network_ema
    emas["executor-123"] = NetworkEMA(ema_verifyx_download_speed=135.0, ema_verifyx_upload_speed=280.0)
    await VerifyXCheck().run(ctx)  # the first sample is recorded

    async def skipped() -> bool:
        verifyx_service.called_with = None
        result = await VerifyXCheck().run(ctx)
        return result.event.reason_code == Msg.FILLER_SKIPPED.reason and verifyx_service.called_with is None

    del emas["executor-123"]  # inactive: the backend sends no EMA for the node
    assert not await skipped()
    emas["executor-123"] = NetworkEMA(ema_verifyx_download_speed=800.0, ema_verifyx_upload_speed=310.0)
    assert not await skipped()  # rebuilt from one sample: measured again
    emas["executor-123"] = NetworkEMA(ema_verifyx_download_speed=805.0, ema_verifyx_upload_speed=311.0)
    assert await skipped()  # a second sample folded in: reuse starts


@pytest.mark.asyncio
async def test_verifyx_measures_an_upload_seeded_after_a_settled_download(context_factory):
    """A node seen with a settled download and no upload: the upload's first reading is not reused alone."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 820.0, "upload_speed": 310.0}}
    )
    state = _filler_state({"executor-123": NetworkEMA(ema_verifyx_download_speed=802.0, ema_verifyx_upload_speed=None)})
    ctx = context_factory(services=build_services(verifyx=verifyx_service), config=build_context_config(), state=state)
    assert (await VerifyXCheck().run(ctx)).event.reason_code == Msg.FILLER_SKIPPED.reason  # nothing to measure yet

    ctx.state.rented_data.network_ema["executor-123"] = NetworkEMA(
        ema_verifyx_download_speed=802.0, ema_verifyx_upload_speed=280.0
    )
    verifyx_service.called_with = None
    assert (await VerifyXCheck().run(ctx)).event.reason_code != Msg.FILLER_SKIPPED.reason
    assert verifyx_service.called_with is not None


@pytest.mark.asyncio
async def test_verifyx_reuses_a_settled_ema_under_a_filler(context_factory):
    """A node seeded before this validator saw it unseeded carries no mark: its EMA is reused, as before."""
    verifyx_service = DummyVerifyXService(success=True, updated_specs={"network": {}})
    state = _filler_state({"executor-123": NetworkEMA(ema_verifyx_download_speed=802.0, ema_verifyx_upload_speed=315.0)})
    ctx = context_factory(services=build_services(verifyx=verifyx_service), config=build_context_config(), state=state)

    assert (await VerifyXCheck().run(ctx)).event.reason_code == Msg.FILLER_SKIPPED.reason
    assert verifyx_service.called_with is None


@pytest.mark.asyncio
async def test_verifyx_failure_without_prev_ema_leaves_specs_empty(context_factory):
    """No prior EMA anywhere — failure branch must not fabricate a state update."""
    verifyx_service = _VerifyXServiceReturning(MockVerifyXResponse(error="failure"))
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(
        specs={"gpu": {"count": 1}},
        rented_data=RentedExecutorsResponse(executors={}, banned_guids=[], network_ema={}),
    )
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is False
    assert "state" not in result.updates


@pytest.mark.asyncio
async def test_verifyx_failure_without_rented_data_does_not_update_state(context_factory):
    """rented_data is None — failure branch must not attempt to read from it."""
    verifyx_service = _VerifyXServiceReturning(MockVerifyXResponse(error="failure"))
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(specs={"gpu": {"count": 1}}, rented_data=None)
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is False
    assert "state" not in result.updates


@pytest.mark.asyncio
async def test_verifyx_success_ema_below_threshold_fails_check(context_factory):
    """Verifyx passes but EMA drops below 100 Mbps threshold → check fails with specific reason."""
    # prev_ema=110, current=0 → new EMA = 0.5*0 + 0.5*110 = 55 < 100
    verifyx_service = DummyVerifyXService(success=True, updated_specs={"network": {}})
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(
        specs={"gpu": {"count": 1}},
        rented_data=_rented_data_with_ema("executor-123", download=110.0),
    )
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.VERIFY_FAILED_NETWORK_SPEED_TOO_SLOW.reason
    assert result.updates["state"].specs["network"]["ema_verifyx_download_speed"] == pytest.approx(55.0)
    assert result.event.remediation.startswith("Average download speed 55.0 Mbps, 100 Mbps required.")
    assert "A 100 Mbit/s network port never passes" in result.event.remediation


@pytest.mark.asyncio
async def test_verifyx_success_ema_at_threshold_passes(context_factory):
    """EMA exactly at 100 Mbps passes (threshold is strictly less-than)."""
    # prev_ema=None, current=100 → EMA = 100.0 (bootstrap)
    verifyx_service = DummyVerifyXService(
        success=True,
        updated_specs={"network": {"download_speed": 100.0, "upload_speed": 50.0}},
    )
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(specs={"gpu": {"count": 1}}, rented_data=None)
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is True


@pytest.mark.asyncio
async def test_verifyx_success_null_network_bootstraps_ema_to_zero_and_fails(context_factory):
    """First run: verifyx passes but network failed → EMA=0.0 < threshold → check fails."""
    verifyx_service = DummyVerifyXService(success=True, updated_specs={"network": {}})
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(specs={"gpu": {"count": 1}}, rented_data=None)
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.VERIFY_FAILED_NETWORK_SPEED_TOO_SLOW.reason
    assert result.updates["state"].specs["network"]["ema_verifyx_download_speed"] == pytest.approx(0.0)
    # a missing upload on a never-measured host stays unseeded
    assert "ema_verifyx_upload_speed" not in result.updates["state"].specs["network"]


@pytest.mark.asyncio
async def test_verifyx_success_null_network_decays_prev_ema(context_factory):
    """Verifyx passes but network failed → EMA decays: compute_ema(prev, 0.0) = 0.5 × prev."""
    verifyx_service = DummyVerifyXService(success=True, updated_specs={"network": {}})
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(
        specs={"gpu": {"count": 1}},
        rented_data=_rented_data_with_ema("executor-123", download=500.0, upload=100.0),
    )
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is True
    net = result.updates["state"].specs["network"]
    # compute_ema(500.0, 0.0) = 0.5 * 500 = 250.0
    assert net["ema_verifyx_download_speed"] == pytest.approx(250.0)
    # compute_ema(100.0, 0.0) = 0.5 * 100 = 50.0
    assert net["ema_verifyx_upload_speed"] == pytest.approx(50.0)
    # raw speed keys must NOT be set when there was no measurement
    assert "verifyx_download_speed" not in net
    assert "verifyx_upload_speed" not in net


@pytest.mark.asyncio
async def test_verifyx_success_null_network_repeated_decays_below_threshold(context_factory):
    """5 consecutive verifyx-pass / network-fail cycles from 500 Mbps → EMA below 100 Mbps."""
    # 500 * 0.5^5 = 15.625 < 100 Mbps
    ema = 500.0
    for _ in range(5):
        verifyx_service = DummyVerifyXService(success=True, updated_specs={"network": {}})
        services = build_services(verifyx=verifyx_service)
        config = build_context_config()
        state = build_state(
            specs={"gpu": {"count": 1}},
            rented_data=_rented_data_with_ema("executor-123", download=ema),
        )
        ctx = context_factory(services=services, config=config, state=state)
        result = await VerifyXCheck().run(ctx)
        ema = result.updates["state"].specs["network"]["ema_verifyx_download_speed"]

    assert ema < 100.0


def _upload_failed_network_stats(download: float = 2100.0) -> dict:
    """What `_verify_network_test` returns when the probe's upload direction failed but the
    Cloudflare download was measured (celium-gpu-verifier#25 keeps the two directions apart)."""
    return {
        "download_speed": download,
        "upload_speed": 0.0,
        "package_download_speed": 700.0,
        "success": False,
        "execution_time_ms": 130_000,
    }


@pytest.mark.asyncio
async def test_verifyx_upload_failure_feeds_the_download_ema_the_measured_download(context_factory):
    """Upload direction failed, download real (flag off, so the probe still passes): the download
    EMA takes the measured Cloudflare reading, not 0.0; the upload EMA only carries the failed
    direction's 0.0 sample and never the download figure."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": _upload_failed_network_stats(2100.0)}
    )
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(
        specs={"gpu": {"count": 1}},
        rented_data=_rented_data_with_ema("executor-123", download=2000.0, upload=900.0),
    )
    ctx = context_factory(services=services, config=config, state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.VERIFY_SUCCESS.reason
    assert result.event.what_we_saw["verifyx_network_success"] is False
    net = result.updates["state"].specs["network"]
    # compute_ema(2000.0, 2100.0) = 2050.0 — the real download, not compute_ema(2000.0, 0.0)
    assert net["verifyx_download_speed"] == pytest.approx(2100.0)
    assert net["ema_verifyx_download_speed"] == pytest.approx(2050.0)
    # compute_ema(900.0, 0.0) = 450.0 — the failed direction decays on its own sample
    assert net["verifyx_upload_speed"] == pytest.approx(0.0)
    assert net["ema_verifyx_upload_speed"] == pytest.approx(450.0)


@pytest.mark.asyncio
async def test_verifyx_repeated_upload_failures_keep_the_download_ema_above_the_gate(
    context_factory,
):
    """Five cycles of a host whose upload never finishes: before 5e4616e each cycle fed the download
    EMA a 0 (2000 × 0.5⁵ = 62.5 < 100 → fatal). Now every cycle feeds the measured download."""
    ema = 2000.0
    for _ in range(5):
        verifyx_service = DummyVerifyXService(
            success=True, updated_specs={"network": _upload_failed_network_stats(2100.0)}
        )
        services = build_services(verifyx=verifyx_service)
        config = build_context_config()
        state = build_state(
            specs={"gpu": {"count": 1}},
            rented_data=_rented_data_with_ema("executor-123", download=ema, upload=900.0),
        )
        ctx = context_factory(services=services, config=config, state=state)

        result = await VerifyXCheck().run(ctx)

        assert result.passed is True
        ema = result.updates["state"].specs["network"]["ema_verifyx_download_speed"]

    assert ema == pytest.approx(2000.0 + 100.0 * (1 - 0.5**5))
    assert ema > 100.0


async def _run_ema_cycle(
    context_factory, *, download, upload=60.0, prev_download=2000.0, prev_upload=900.0
):
    """One real VerifyXCheck.run over a passing probe whose network block carries `download` and
    `upload` exactly as the service hands them over (no coercion in the double)."""
    network = {"download_speed": download, "upload_speed": upload, "package_download_speed": 700.0}
    verifyx_service = DummyVerifyXService(success=True, updated_specs={"network": network})
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(
        specs={"gpu": {"count": 1}},
        rented_data=_rented_data_with_ema(
            "executor-123", download=prev_download, upload=prev_upload
        ),
    )
    ctx = context_factory(services=services, config=config, state=state)
    return await VerifyXCheck().run(ctx)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "download,expected_ema,published",
    [
        # a real reading → compute_ema(2000, 2100) = 2050 and the raw sample is published
        (2100.0, 2050.0, True),
        # a failed measurement → compute_ema(2000, 0.0) = 1000 decays
        (None, 1000.0, False),
        # malformed readings never reach compute_ema: the previous EMA stands, nothing published
        ("fast", 2000.0, False),
        (float("nan"), 2000.0, False),
        (float("inf"), 2000.0, False),
        (-25.0, 2000.0, False),
        (True, 2000.0, False),
    ],
    ids=["float", "none", "str", "nan", "inf", "negative", "bool"],
)
async def test_verifyx_download_reading_feeds_the_ema_only_when_it_is_a_number(
    context_factory, caplog, download, expected_ema, published
):
    with caplog.at_level(logging.WARNING):
        result = await _run_ema_cycle(context_factory, download=download)

    assert result.passed is True
    net = result.updates["state"].specs["network"]
    assert net["ema_verifyx_download_speed"] == pytest.approx(expected_ema)
    assert ("verifyx_download_speed" in net) is published
    # the upload direction is untouched by the download reading: compute_ema(900, 60) = 480
    assert net["ema_verifyx_upload_speed"] == pytest.approx(480.0)
    unavailable = result.event.what_we_saw.get("unavailable_speed_readings")
    unavailable_logs = [
        rec for rec in caplog.records if "speed reading unavailable" in rec.getMessage()
    ]
    if download is not None and expected_ema == 2000.0:
        assert unavailable == ["download"]
        assert len(unavailable_logs) == 1
        # the log names the type, never the value (a malformed payload is not ours to echo)
        logged = unavailable_logs[0].msg.to_full_string()
        assert type(download).__name__ in logged
        assert "fast" not in logged
    else:
        assert unavailable is None
        assert unavailable_logs == []


@pytest.mark.asyncio
async def test_verifyx_ema_over_a_sequence_of_good_missing_and_malformed_readings(
    context_factory,
):
    """Five consecutive cycles through the real EMA path; the EMA after each is asserted."""
    ema = 2000.0
    expected_after = [
        ("fast", 2000.0),  # stands
        (None, 1000.0),  # decays: 0.5 × 2000
        (float("nan"), 1000.0),  # stands
        (float("inf"), 1000.0),  # stands
        (2100.0, 1550.0),  # 0.5 × 2100 + 0.5 × 1000
    ]
    for reading, expected in expected_after:
        result = await _run_ema_cycle(context_factory, download=reading, prev_download=ema)
        ema = result.updates["state"].specs["network"]["ema_verifyx_download_speed"]
        assert ema == pytest.approx(expected), reading


@pytest.mark.asyncio
async def test_verifyx_malformed_upload_keeps_the_upload_ema_and_updates_the_download(
    context_factory,
):
    result = await _run_ema_cycle(context_factory, download=2100.0, upload="fast")

    assert result.passed is True
    net = result.updates["state"].specs["network"]
    assert net["ema_verifyx_download_speed"] == pytest.approx(2050.0)
    assert net["verifyx_download_speed"] == pytest.approx(2100.0)
    assert net["ema_verifyx_upload_speed"] == pytest.approx(900.0)
    assert "verifyx_upload_speed" not in net
    assert result.event.what_we_saw["unavailable_speed_readings"] == ["upload"]


@pytest.mark.asyncio
async def test_verifyx_malformed_download_on_a_never_measured_host_leaves_the_ema_unseeded(
    context_factory,
):
    """No previous EMA to keep: the check passes without an EMA (like the DAH-3011 deferral) and
    the event says why, instead of a TypeError inside compute_ema."""
    result = await _run_ema_cycle(
        context_factory, download="fast", prev_download=None, prev_upload=None
    )

    assert result.passed is True
    net = result.updates["state"].specs["network"]
    assert "ema_verifyx_download_speed" not in net
    assert "verifyx_download_speed" not in net
    assert net["ema_verifyx_upload_speed"] == pytest.approx(60.0)
    assert result.event.what_we_saw["unavailable_speed_readings"] == ["download"]


@pytest.mark.asyncio
async def test_verifyx_keeps_the_scrapes_disk_breakdown(context_factory):
    """VerifyX measures only total/used/free, so its dict must not evict the scrape's own
    docker usage fields (DAH-2514) — they would be dropped on every node where VerifyX runs."""
    # Arrange
    verifyx_service = DummyVerifyXService(
        success=True,
        updated_specs={"hard_disk": {"total": 1000, "used": 400, "free": 600}, "network": {}},
    )
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(
        specs={
            "gpu": {"count": 1},
            "hard_disk": {"total": 999, "used": 399, "free": 600, "images": 120, "volumes": 250},
        }
    )
    ctx = context_factory(services=services, config=config, state=state)

    # Act
    result = await VerifyXCheck().run(ctx)

    # Assert — the scrape's figures win (they release the filler caches), the breakdown survives
    hard_disk = result.updates["state"].specs["hard_disk"]
    assert hard_disk["total"] == 999
    assert hard_disk["used"] == 399
    assert hard_disk["images"] == 120
    assert hard_disk["volumes"] == 250


@pytest.mark.asyncio
async def test_verifyx_fills_the_disk_totals_a_failed_scrape_left_out(context_factory):
    verifyx_service = DummyVerifyXService(
        success=True,
        updated_specs={"hard_disk": {"total": 1000, "used": 400, "free": 600}, "network": {}},
    )
    ctx = context_factory(
        services=build_services(verifyx=verifyx_service),
        config=build_context_config(),
        state=build_state(specs={"gpu": {"count": 1}, "hard_disk": {"disk_type": "nvme"}}),
    )

    hard_disk = (await VerifyXCheck().run(ctx)).updates["state"].specs["hard_disk"]

    assert (hard_disk["free"], hard_disk["disk_type"]) == (600, "nvme")


@pytest.mark.asyncio
async def test_verifyx_success_path_emits_no_verifyx_failed_log(
    context_factory, caplog
):
    """Regression: success path MUST NOT emit the new VerifyX failure log line."""
    updated_specs = {"ram": {"total": "64GB"}, "hard_disk": {"total": "1TB"}, "network": {"download_speed": 500.0, "upload_speed": 100.0}}
    verifyx_service = DummyVerifyXService(success=True, updated_specs=updated_specs)
    services = build_services(verifyx=verifyx_service)
    config = build_context_config()
    state = build_state(specs={"gpu": {"count": 1}, "cpu": {"cores": 4}})
    ctx = context_factory(services=services, config=config, state=state)

    with caplog.at_level(logging.ERROR):
        result = await VerifyXCheck().run(ctx)

    assert result.passed is True
    # Success path never populates diagnostics
    response_attr = getattr(result.event, "what_we_saw", {})
    assert "failure_class" not in response_attr
    # No ERROR log lines naming the new VerifyX failure event
    assert not any(
        "VerifyX validation failed" in rec.getMessage() for rec in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upload,prev_upload,filler,expected_pass,expected_probe,expected_ema",
    [
        # F-1654: download fine, upload 4 Mbps on a known host; the stored 5 is below the floor, so the
        # reading is judged alone: 4 < 10 fails
        (4.0, 5.0, False, False, True, 4.0),
        # at and above the floor passes
        (10.0, 10.0, False, True, True, 10.0),
        (60.0, 900.0, False, True, True, 480.0),
        (60.0, 60.0, False, True, True, 60.0),
        # a missing reading lowers the EMA and is judged, a 0.0 is judged alone against a below-floor EMA;
        # a malformed one keeps it, judged
        (None, 5.0, False, False, True, 2.5),
        (0.0, 5.0, False, False, True, 0.0),
        (float("nan"), 5.0, False, False, True, 5.0),
        # a never-measured upload with no sample stays unseeded, not failed; a 0.0 sample is judged
        (None, None, False, True, True, None),
        (0.0, None, False, False, True, 0.0),
        # an active filler skips the probe only when the stored upload EMA is at the floor
        (4.0, 5.0, True, False, True, 4.0),
        (10.0, 10.0, True, True, False, 10.0),
        (60.0, 60.0, True, True, False, 60.0),
        # recovery under a filler: the below-floor node is probed and its good reading counts
        (60.0, 5.0, True, True, True, 60.0),
    ],
)
async def test_verifyx_upload_floor(
    context_factory, upload, prev_upload, filler, expected_pass, expected_probe, expected_ema
):
    rented = _rented_data_with_ema("executor-123", download=2000.0, upload=prev_upload)
    rented.filler_containers_by_executor = {"executor-123": "filler_active"} if filler else {}
    service = DummyVerifyXService(
        success=True,
        updated_specs={"network": {"download_speed": 2100.0, "upload_speed": upload}},
    )
    ctx = context_factory(
        services=build_services(verifyx=service),
        config=build_context_config(),
        state=build_state(specs={"gpu": {"count": 1}}, rented_data=rented),
    )

    result = await VerifyXCheck().run(ctx)

    assert result.passed is expected_pass
    assert (service.called_with is not None) == expected_probe
    network = result.updates["state"].specs["network"]
    ema = None if expected_ema is None else pytest.approx(expected_ema)
    assert network.get("ema_verifyx_upload_speed") == ema
    if expected_probe:
        gate = result.event.what_we_saw["network_gate"]
        assert gate["upload_floor_mbps"] == 10.0
        assert gate["ema_upload"] == ema
    if not expected_pass:
        assert result.event.reason_code == Msg.VERIFY_FAILED_NETWORK_SPEED_TOO_SLOW.reason
        assert result.event.what_we_saw["direction"] == "upload"
        assert result.event.what_we_saw["ema_verifyx_upload_speed"] == ema


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prev_upload,uploads,expected",
    [
        # a stored EMA below the floor predates it: a recovered 12 Mbps is judged alone and passes
        (2.0, [12.0] * 3, [(True, 12.0, 12.0)] * 3),
        # a host blocking its own upload (0.0) cannot turn 4 -> 0 -> 0 into a pass
        (5.0, [4.0, 0.0, 0.0], [(False, 4.0, 5.0), (False, 0.0, 5.0), (False, 0.0, 5.0)]),
        # a stored EMA at the floor averages: one slow reading passes, then the next fails and keeps 12
        (20.0, [4.0, 4.0, 4.0], [(True, 12.0, 12.0), (False, 8.0, 12.0), (False, 8.0, 12.0)]),
        # missing readings on a never-measured upload leave it unseeded, never a synthetic 0
        (None, [None] * 3, [(True, None, None)] * 3),
    ],
)
async def test_verifyx_upload_floor_transitions(context_factory, prev_upload, uploads, expected):
    """Round trip as the backend runs it: save_executor_into_db stores specs only on a passing
    cycle, so a failed cycle's EMA never becomes the next cycle's stored one (review 5704509865)."""
    stored = prev_upload
    outcomes = []
    for upload in uploads:
        result = await _run_ema_cycle(context_factory, download=2100.0, upload=upload, prev_upload=stored)
        ema = result.updates["state"].specs["network"].get("ema_verifyx_upload_speed")
        if result.passed:
            stored = ema
        outcomes.append((result.passed, ema, stored))
    assert outcomes == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kept_before,prev_upload,expected_pass,expected_ema",
    [
        # within MAX_KEPT_UPLOAD_PROBES the 429 keeps the stored EMA, and that EMA is judged
        (0, 5.0, False, 5.0),
        (verifyx_module.MAX_KEPT_UPLOAD_PROBES - 1, 5.0, False, 5.0),
        (0, 10.0, True, 10.0),
        (verifyx_module.MAX_KEPT_UPLOAD_PROBES - 1, 10.0, True, 10.0),
        # past the cap the probe's 0.0 is fed and judged
        (verifyx_module.MAX_KEPT_UPLOAD_PROBES, 5.0, False, 0.0),
        (verifyx_module.MAX_KEPT_UPLOAD_PROBES, 10.0, False, 5.0),
    ],
)
async def test_verifyx_upload_floor_across_the_429_fallback_cap(
    context_factory, kept_before, prev_upload, expected_pass, expected_ema
):
    verifyx_module._kept_upload_probes[("miner-hotkey", "executor-123")] = kept_before
    network = {"download_speed": 2100.0, "upload_speed": 0.0, "cloudflare_upload_fallback": True}
    ctx = context_factory(
        services=build_services(
            verifyx=DummyVerifyXService(success=True, updated_specs={"network": network})
        ),
        config=build_context_config(),
        state=build_state(
            specs={"gpu": {"count": 1}},
            rented_data=_rented_data_with_ema("executor-123", download=2000.0, upload=prev_upload),
        ),
    )

    result = await VerifyXCheck().run(ctx)

    assert result.passed is expected_pass
    ema = result.updates["state"].specs["network"]["ema_verifyx_upload_speed"]
    assert ema == pytest.approx(expected_ema)


@pytest.mark.asyncio
async def test_verifyx_upload_floor_not_judged_on_a_first_pass_never_measured_upload(
    context_factory,
):
    network = {"download_speed": 2000.0, "upload_speed": 4.0}
    verifyx_service = DummyVerifyXService(success=True, updated_specs={"network": network})
    ctx = context_factory(
        services=build_services(verifyx=verifyx_service),
        config=build_context_config(first_pass=True),
        state=build_state(
            specs={"gpu": {"count": 1}},
            rented_data=_rented_data_with_ema("executor-123", download=2000.0, upload=None),
        ),
    )

    result = await VerifyXCheck().run(ctx)

    assert result.passed is True


@pytest.mark.parametrize(
    "upload,prev_upload,fallback,expected",
    [
        (4.0, 5.0, False, False),
        (60.0, 900.0, False, True),
        (None, 5.0, False, False),
        (0.0, 5.0, False, False),
        (None, None, False, True),
        (0.0, None, False, False),
        (None, None, True, True),
        (0.0, 5.0, True, False),
        (0.0, 10.0, True, True),
    ],
)
def test_verifyx_verdict_applies_the_upload_floor(upload, prev_upload, fallback, expected):
    from neurons.validators.src.services.task.checks.verifyx import verifyx_verdict

    prev = NetworkEMA(ema_verifyx_download_speed=2000.0, ema_verifyx_upload_speed=prev_upload)
    network = {"download_speed": 2100.0, "upload_speed": upload}
    if fallback:
        network["cloudflare_upload_fallback"] = True
    data = {"success": True, "network": network}

    assert verifyx_verdict(data, prev, first_pass=False) is expected


@pytest.mark.asyncio
# prev_ema, current=0 -> EMA half of it: 99.96 and 99.99999999 must not read as 100.0
@pytest.mark.parametrize("prev_download", [199.92, 199.99999998])
async def test_an_average_speed_just_under_the_floor_never_shows_as_meeting_it(context_factory, prev_download):
    services = build_services(verifyx=DummyVerifyXService(success=True, updated_specs={"network": {}}))
    state = build_state(
        specs={"gpu": {"count": 1}},
        rented_data=_rented_data_with_ema("executor-123", download=prev_download),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.event.remediation.startswith("Average download speed 99.9 Mbps, 100 Mbps required.")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_key_prefix,stored_ema,expect_skip",
    [
        ("rental_probe_failed", (500.0, 70.0), True),
        (None, (500.0, 70.0), False),  # no standing failure: measured as before
        ("rental_probe_failed", None, False),  # never measured: no EMA to reuse, so it runs
        ("other_prefix", (500.0, 70.0), False),
        # a stored EMA under a floor is judged: a skip would pass it the cycle the probe clears
        ("rental_probe_failed", (80.0, 70.0), False),
        ("rental_probe_failed", (500.0, 5.0), False),
    ],
)
async def test_verifyx_skips_while_a_standing_rental_probe_failure_fails_the_cycle(
    context_factory, failure_key_prefix, stored_ema, expect_skip
):
    """A standing probe failure fails the cycle and holds the VerifyX sample anyway; skipping VerifyX leaves
    the probe, the only check that clears it, enough cycle time on a slow link."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 500.0, "upload_speed": 100.0}}
    )
    services = build_services(verifyx=verifyx_service)
    state = build_state(
        specs={"gpu": {"count": 8}},
        rented_data=RentedExecutorsResponse(
            executors={},
            banned_guids=[],
            network_ema=(
                {"executor-123": NetworkEMA(ema_verifyx_download_speed=stored_ema[0], ema_verifyx_upload_speed=stored_ema[1])}
                if stored_ema
                else {}
            ),
        ),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)
    if failure_key_prefix:
        await services.redis.set(f"{failure_key_prefix}:{ctx.executor.uuid}", "container_create:gpu_flags")

    result = await VerifyXCheck().run(ctx)

    assert result.passed is True
    assert (result.event.reason_code == Msg.STANDING_PROBE_FAILURE_SKIPPED.reason) is expect_skip
    assert (verifyx_service.called_with is None) is expect_skip
    if expect_skip:
        assert result.updates["state"].specs["network"]["ema_verifyx_download_speed"] == pytest.approx(500.0)
    assert result.updates.get("state", ctx.state).verifyx_skipped_for_standing_probe_failure is expect_skip


@pytest.mark.asyncio
@pytest.mark.real_rental_probe_proof
async def test_verifyx_skips_on_a_node_no_rental_probe_has_passed_on(context_factory):
    """Follow-up of lio#2442: earlier checks reserved cycle time only for a recorded probe failure, so a node no probe
    had passed on could be left too little time for its first probe on every cycle and stay hidden for good."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 500.0, "upload_speed": 100.0}}
    )
    services = build_services(verifyx=verifyx_service)
    state = build_state(
        specs={"gpu": {"count": 8}},
        rented_data=RentedExecutorsResponse(
            executors={},
            banned_guids=[],
            network_ema={"executor-123": NetworkEMA(ema_verifyx_download_speed=500.0, ema_verifyx_upload_speed=70.0)},
        ),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await VerifyXCheck().run(ctx)

    assert result.event.reason_code == Msg.STANDING_PROBE_FAILURE_SKIPPED.reason
    assert verifyx_service.called_with is None
    assert result.updates["state"].verifyx_skipped_for_standing_probe_failure is True


@pytest.mark.asyncio
async def test_verifyx_skip_uses_the_kept_ema_once_the_backend_stops_sending_it(context_factory):
    """The backend sends the EMA for active and filler nodes only; the failed cycles make the node inactive."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 500.0, "upload_speed": 100.0}}
    )
    services = build_services(verifyx=verifyx_service)

    def run_with(network_ema):
        state = build_state(
            specs={"gpu": {"count": 8}},
            rented_data=RentedExecutorsResponse(executors={}, banned_guids=[], network_ema=network_ema),
        )
        return context_factory(services=services, config=build_context_config(), state=state)

    active = run_with({"executor-123": NetworkEMA(ema_verifyx_download_speed=500.0, ema_verifyx_upload_speed=70.0)})
    await VerifyXCheck().run(active)  # measured while active; the EMA is kept
    verifyx_service.called_with = None
    inactive = run_with({})
    await services.redis.set(f"rental_probe_failed:{inactive.executor.uuid}", "container_create:gpu_flags")

    result = await VerifyXCheck().run(inactive)

    assert result.event.reason_code == Msg.STANDING_PROBE_FAILURE_SKIPPED.reason
    assert verifyx_service.called_with is None
    assert result.updates["state"].specs["network"]["ema_verifyx_download_speed"] == pytest.approx(500.0)


@pytest.mark.asyncio
async def test_a_measured_run_seeds_the_kept_ema_for_a_node_already_inactive(context_factory):
    """A node inactive at deploy never got the backend's EMA: its own measured run seeds the copy."""
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 500.0, "upload_speed": 100.0}}
    )
    services = build_services(verifyx=verifyx_service)

    def inactive_run():
        state = build_state(
            specs={"gpu": {"count": 8}},
            rented_data=RentedExecutorsResponse(executors={}, banned_guids=[], network_ema={}),
        )
        return context_factory(services=services, config=build_context_config(), state=state)

    await VerifyXCheck().run(inactive_run())  # measured with no EMA from the backend
    verifyx_service.called_with = None
    standing = inactive_run()
    await services.redis.set(f"rental_probe_failed:{standing.executor.uuid}", "container_create:gpu_flags")

    result = await VerifyXCheck().run(standing)

    assert result.event.reason_code == Msg.STANDING_PROBE_FAILURE_SKIPPED.reason
    assert verifyx_service.called_with is None
    assert result.updates["state"].specs["network"]["ema_verifyx_download_speed"] == pytest.approx(500.0)


_KEPT_POD = "11111111-2222-3333-4444-555555555555"
_KB_PER_GB = 1024 * 1024


def _kept_volume_state(by_volume: dict | None, kept_ids: list[str]):
    hard_disk = {} if by_volume is None else {"by_volume": by_volume}
    return build_state(
        specs={"gpu": {"count": 8}, "hard_disk": hard_disk},
        rented_data=RentedExecutorsResponse(
            executors={}, banned_guids=[], network_ema={}, retained_volume_pod_ids=kept_ids
        ),
    )


@pytest.mark.parametrize("first_pass", [False, True])
@pytest.mark.asyncio
async def test_a_kept_volume_claim_never_lowers_the_storage_floor(context_factory, monkeypatch, first_pass):
    # review: the per-volume size is the node's own report, so an oversized claim for a retained id must not
    # lower the floor this challenge measures independently
    monkeypatch.setattr(verifyx_module.settings.verifyx, "STORAGE_MIN_AVAILABLE_GB", 100)
    monkeypatch.setattr(verifyx_module.settings, "MIN_FREE_DISK_GB", 50)
    verifyx_service = DummyVerifyXService(
        success=True, updated_specs={"network": {"download_speed": 510.0, "upload_speed": 100.0}}
    )
    ctx = context_factory(
        services=build_services(verifyx=verifyx_service),
        config=build_context_config(first_pass=first_pass),
        state=_kept_volume_state({f"volume_{_KEPT_POD}": 500 * _KB_PER_GB}, [_KEPT_POD]),
    )

    await VerifyXCheck().run(ctx)

    overrides = verifyx_service.called_with.get("challenge_config_overrides") or {}
    assert "storage_min_available_gb" not in overrides


@pytest.mark.parametrize(
    "error, storage_ok, kept_ids, warned",
    [
        ("Insufficient storage: 58 GB allocated, 100 GB required", False, [_KEPT_POD], True),
        # the disk write failed: the node's own error text does not say "storage"
        ("write failed: No space left on device", False, [_KEPT_POD], True),
        ("Insufficient storage: 58 GB allocated, 100 GB required", False, [], False),
        ("Insufficient memory", True, [_KEPT_POD], False),
    ],
)
@pytest.mark.asyncio
async def test_a_storage_failure_tells_the_owner_to_leave_a_stopped_renters_files(
    context_factory, error, storage_ok, kept_ids, warned
):
    data = {"success": False, "errors": [error], "hard_disk": {"success": storage_ok}}
    ctx = context_factory(
        services=build_services(verifyx=_VerifyXServiceReturning(MockVerifyXResponse(data=data))),
        config=build_context_config(),
        state=_kept_volume_state({f"volume_{_KEPT_POD}": 500 * _KB_PER_GB}, kept_ids),
    )

    result = await VerifyXCheck().run(ctx)

    assert result.passed is False
    assert ("Do not delete the Docker volumes" in result.event.remediation) is warned
    assert result.event.remediation.endswith(Msg.VERIFY_FAILED.remediation)

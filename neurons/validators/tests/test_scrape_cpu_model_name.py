"""A host that reports the raw family/model ("06/cf") gets a readable CPU name in its specs, and the
validator's TDX host check still accepts it."""

from __future__ import annotations

import pytest

from services.task.checks.machine_spec_scrape import normalize_liumd_specs
from services.task.checks.tdx_host import TdxHostCheck


@pytest.mark.parametrize(
    "raw, shown",
    [
        ("06/cf", "Intel Xeon 5th Gen Scalable (Emerald Rapids), CPUID 06/cf"),
        ("06/ad", "Intel Xeon 6 (Granite Rapids), CPUID 06/ad"),
        ("06/7f", "06/7f"),  # an id not in the table stays as the host printed it
        ("19/11", "19/11"),  # not Intel family 6
        ("Intel(R) Xeon(R) Platinum 8592+", "Intel(R) Xeon(R) Platinum 8592+"),
        ("", ""),
    ],
)
def test_a_raw_cpuid_gets_a_name_and_a_real_name_is_kept(raw, shown):
    assert normalize_liumd_specs({"data_cpu": {"cpu_model": raw}})["cpu"]["model"] == shown


@pytest.mark.parametrize("model", ["06/cf", "Intel Xeon 5th Gen Scalable (Emerald Rapids), CPUID 06/cf"])
def test_the_tdx_host_check_still_accepts_the_named_and_the_raw_form(model):
    assert TdxHostCheck.is_tdx_capable(model)


def test_the_tdx_host_check_does_not_read_a_cpuid_inside_another_name():
    assert not TdxHostCheck.is_tdx_capable("Intel(R) Core(TM) i9 06/cf edition")

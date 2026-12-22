"""A host whose lscpu prints the raw family/model ("06/cf") gets a readable CPU name in its specs, and the
validator's TDX host check still accepts it."""

from __future__ import annotations


import pytest

from services.task.checks.tdx_host import TdxHostCheck


@pytest.mark.parametrize("model", ["06/cf", "Intel Xeon 5th Gen Scalable (Emerald Rapids), CPUID 06/cf"])
def test_the_tdx_host_check_still_accepts_the_named_and_the_raw_form(model):
    assert TdxHostCheck.is_tdx_capable(model)


def test_the_tdx_host_check_does_not_read_a_cpuid_inside_another_name():
    assert not TdxHostCheck.is_tdx_capable("Intel(R) Core(TM) i9 06/cf edition")

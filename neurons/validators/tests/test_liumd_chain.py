"""The vendored validator library must export the chain check the answer needs (DAH-2834)."""

from __future__ import annotations

from services.liumd_chain import CHAIN_VERSION, _chain_lib, chain_problem


def test_the_vendored_library_exports_verify_chain():
    # a library from the old build has only `verify`: every enforce answer would fail as
    # chain_lib_missing and every shadow sample would log a mismatch
    assert _chain_lib() is not None


def test_an_answer_without_a_chain_is_chain_missing_not_a_library_failure():
    assert chain_problem(nonce="n", specs={}, raw_steps={}, chain=None) == "chain_missing"
    assert (
        chain_problem(nonce="n", specs={}, raw_steps={}, chain={"version": "other"})
        == "chain_missing"
    )
    assert CHAIN_VERSION == "lium-chain/1"

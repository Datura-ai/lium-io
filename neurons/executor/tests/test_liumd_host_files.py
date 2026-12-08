"""The host files the executor image gives `liumd run`."""

import json
import os
import stat

import liumd_host_files as hf


def test_the_host_files_have_the_shapes_liumd_reads(tmp_path):
    etc, nonces = tmp_path / "etc/liumd", tmp_path / "var/lib/liumd/nonces"

    hf.write_host_files(
        etc_dir=etc,
        nonce_dir=nonces,
        validator_hotkeys={"current": "5Current", "next": "5Next"},
        miner_hotkey=" 5Miner \n",
        pool_hotkey="5Pool",
        account_claim="claim-abc",
        port_range="20000-20010",
        port_mappings=None,
        ssh_port=2200,
    )

    assert (etc / "validator_hotkeys").read_text() == "5Current\n5Next\n"
    assert (etc / "miner_hotkey").read_text() == "5Miner\n"
    assert (etc / "pool_hotkey").read_text() == "5Pool\n"
    assert (etc / "account_claim").read_text() == "claim-abc\n"
    assert json.loads((etc / "ports.json").read_text()) == {
        "port_range": "20000-20010",
        "port_mappings": None,
        "ssh_port": 2200,
    }
    for name in ("validator_hotkeys", "miner_hotkey", "pool_hotkey", "account_claim", "ports.json"):
        assert stat.S_IMODE((etc / name).stat().st_mode) == 0o644
    assert nonces.is_dir() and os.access(nonces, os.W_OK)
    assert stat.S_IMODE(nonces.stat().st_mode) == 0o700
    assert [p.name for p in etc.iterdir() if p.name.startswith(".")] == []


def test_an_unset_port_setting_is_null_not_an_empty_string():
    doc = json.loads(hf.ports_json_text("", "[[2000, 20000]]", 22))
    assert doc == {"port_range": None, "port_mappings": "[[2000, 20000]]", "ssh_port": 22}


def test_host_reads_the_executor_settings(tmp_path, monkeypatch):
    import core.config as config

    monkeypatch.setattr(hf, "ETC_DIR", tmp_path / "etc")
    monkeypatch.setattr(hf, "NONCE_DIR", tmp_path / "nonces")
    monkeypatch.setattr(config.settings, "RENTING_PORT_RANGE", "30000-30004")
    monkeypatch.setattr(config.settings, "RENTING_PORT_MAPPINGS", None)
    monkeypatch.setattr(config.settings, "SSH_PORT", 2222)
    monkeypatch.setattr(config.settings, "LIUM_POOL_HOTKEY", "5StagingPool")

    assert hf.main(["host"]) == 0

    assert (tmp_path / "etc/validator_hotkeys").read_text().splitlines() == list(
        config.VALIDATOR_HOTKEYS_SS58.values()
    )
    assert (
        tmp_path / "etc/miner_hotkey"
    ).read_text() == f"{config.settings.MINER_HOTKEY_SS58_ADDRESS}\n"
    assert (tmp_path / "etc/pool_hotkey").read_text() == "5StagingPool\n"
    assert json.loads((tmp_path / "etc/ports.json").read_text()) == {
        "port_range": "30000-30004",
        "port_mappings": None,
        "ssh_port": 2222,
    }


def test_an_unknown_command_is_refused():
    assert hf.main(["everything"]) == 2


def test_a_pool_equal_to_the_portal_hotkey_reaches_liumd_as_no_pool(tmp_path, monkeypatch):
    """liumd knows no portal hotkey of its own; the executor drops one here, as accepted_miner_hotkeys does."""
    import core.config as config

    monkeypatch.setattr(hf, "ETC_DIR", tmp_path / "etc")
    monkeypatch.setattr(hf, "NONCE_DIR", tmp_path / "nonces")
    monkeypatch.setattr(config.settings, "LIUM_POOL_HOTKEY", config.settings.DEFAULT_MINER_HOTKEY)

    assert hf.main(["host"]) == 0

    assert (tmp_path / "etc/pool_hotkey").read_text() == "\n"

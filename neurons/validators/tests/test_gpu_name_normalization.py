import pytest

from services.gpu_spec_table import normalize_gpu_model

V100 = "NVIDIA Tesla V100 Tensor Core GPU"


@pytest.mark.parametrize(
    "raw",
    [
        "Tesla V100-SXM2-16GB",
        "Tesla V100-SXM2-32GB",
        "Tesla V100-PCIE-16GB",
        "Tesla V100-PCIE-32GB",
        # 18 Nov: a DGX Station V100 was refused as an unsupported model
        "Tesla V100-DGXS-16GB",
        "Tesla V100-DGXS-32GB",
        "Tesla V100-SXM3-32GB",
        "Tesla V100-FHHL-16GB",
        "Tesla V100-SXM2-32GB-LS",
        " Tesla V100-DGXS-32GB ",
        # 27 Dec: the add-node check refused a V100S as an unsupported model
        "Tesla V100S-PCIE-32GB",
    ],
)
def test_every_v100_board_name_is_a_v100(raw):
    assert normalize_gpu_model(raw) == V100


@pytest.mark.parametrize("raw", ["Tesla V100-PCIE-24GB", "Tesla V100-PCIE-32GB-extra"])
def test_names_outside_the_v100_boards_pass_through(raw):
    # a size no V100 has is not one
    assert normalize_gpu_model(raw) == raw


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        # ticket-1398 (25 Nov): the add-node check refused a P100 the driver names by its board
        ("Tesla P100-PCIE-16GB", "NVIDIA Tesla P100"),
        ("Tesla P100-PCIE-12GB", "NVIDIA Tesla P100"),
        ("Tesla P100-SXM2-16GB", "NVIDIA Tesla P100"),
        ("Tesla P40", "NVIDIA Tesla P40"),
        ("Tesla M40", "NVIDIA Tesla M40"),
        ("Tesla M40 24GB", "NVIDIA Tesla M40"),
        (" Tesla P100-PCIE-16GB ", "NVIDIA Tesla P100"),
    ],
)
def test_every_tesla_board_name_is_its_rate_key(raw, canonical):
    assert normalize_gpu_model(raw) == canonical


@pytest.mark.parametrize("raw", ["Quadro P4000", "Quadro RTX 5000", "Quadro RTX 6000", "Quadro RTX 8000"])
def test_a_quadro_named_without_the_nvidia_prefix_is_its_rate_key(raw):
    assert normalize_gpu_model(raw) == f"NVIDIA {raw}"


@pytest.mark.parametrize("raw", ["Quadro P2000", "Tesla K80", "Tesla P4", "Tesla P100-PCIE-16GB-extra"])
def test_a_card_with_no_rate_key_passes_through(raw):
    assert normalize_gpu_model(raw) == raw


def test_the_preflight_and_reference_lookup_accept_a_p100_board_name():
    from services.gpu_spec_table import reference_gpu_model

    assert reference_gpu_model("Tesla P100-PCIE-16GB", 16384) == "NVIDIA Tesla P100"


def test_a_memory_size_inside_the_name_is_its_models_size_variant():
    assert normalize_gpu_model("NVIDIA RTX PRO 5000 72GB Blackwell") == "NVIDIA RTX PRO 5000 Blackwell"
    assert normalize_gpu_model("NVIDIA H100 80GB PCIe") == "NVIDIA H100 PCIe"


@pytest.mark.parametrize(
    "raw",
    [
        "NVIDIA H100 80GB HBM3",
        "NVIDIA A100 80GB PCIe",
        "NVIDIA A800 80GB PCIe",
        "NVIDIA RTX PRO 5000 Blackwell",
        "NVIDIA RTX PRO 9000 72GB Blackwell",
    ],
)
def test_a_name_that_is_a_key_or_whose_family_is_not_passes_through(raw):
    assert normalize_gpu_model(raw) == raw


@pytest.mark.parametrize(
    ("raw", "canonical", "base"),
    [
        ("NVIDIA GeForce GTX 1060 3GB", "NVIDIA GeForce GTX 1060", "GTX 1060"),
        ("NVIDIA GeForce GTX 1060 6GB", "NVIDIA GeForce GTX 1060", "GTX 1060"),
        ("NVIDIA RTX A2000 12GB", "NVIDIA RTX A2000", "RTX A2000"),
    ],
)
def test_a_memory_size_at_the_end_of_the_name_is_its_models_size_variant(raw, canonical, base):
    """The driver names some cards with their size at the end: they are listed and paid as their model, not as
    whatever card a reference lookup picks for their VRAM (a 6 GB GTX 1060 was paid as an RTX 2060)."""
    from incentive.config import BASE_GPU_MAP
    from services.gpu_spec_table import reference_gpu_model

    assert normalize_gpu_model(raw) == canonical
    assert BASE_GPU_MAP[reference_gpu_model(raw, int(raw.split()[-1][:-2]) * 1024)] == base


@pytest.mark.parametrize(
    "raw",
    [
        "NVIDIA GeForce RTX 4090 48GB",
        "NVIDIA GeForce RTX 4080 SUPER 32GB",
        "NVIDIA GeForce RTX 2080 Ti 22GB",
        "NVIDIA GeForce GTX 1060 5GB",
        "NVIDIA GeForce RTX 3090 48GB",
    ],
)
def test_a_size_at_the_end_that_is_a_key_or_not_its_models_size_passes_through(raw):
    assert normalize_gpu_model(raw) == raw


def test_a_spec_verified_under_the_raw_name_is_not_a_gpu_change():
    from services.gpu_spec_table import H100_PCIE, H100_SXM
    from services.task.checks.gpu_fingerprint import as_listed, listed_model

    stored, now = "NVIDIA RTX PRO 5000 72GB Blackwell:8", "NVIDIA RTX PRO 5000 Blackwell:8"
    assert as_listed(stored) == as_listed(now)
    assert listed_model(stored) == listed_model(now)
    # the existing pair and a spec with no count are unchanged
    assert as_listed(f"{H100_SXM}:8") == f"{H100_PCIE}:8"
    assert as_listed("NVIDIA GeForce RTX 4090:2") == "NVIDIA GeForce RTX 4090:2"
    assert as_listed("no-count") == "no-count"

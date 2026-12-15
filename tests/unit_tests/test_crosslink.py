"""Tests for the cross-linked peptide tokenizer."""

import pytest
import torch
from depthcharge.constants import H2O, PROTON
from depthcharge.tokenizers import PeptideTokenizer

from casanovo.denovo.crosslink import (
    MskbXLPeptideTokenizer,
    XLPeptideTokenizer,
)

RESIDUES = {"K[Xlink:DSSO]": 207.096845, "[Acetyl]-": 42.010565}
XL_SEQUENCE = "PEK[Xlink:DSSO]R_GK[Xlink:DSSO]R"


@pytest.fixture
def tokenizer():
    return XLPeptideTokenizer(residues=RESIDUES, reverse=True)


def test_linear_target_tokenizes_as_before(tokenizer):
    linear = "[Acetyl]-PEPK[Xlink:DSSO]IDE"
    reference = PeptideTokenizer(residues=RESIDUES, reverse=True)

    expected = reference.tokenize(linear, add_stop=True, to_strings=True)
    actual = tokenizer.tokenize(linear, add_stop=True, to_strings=True)

    assert actual == expected


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "sequence",
    [XL_SEQUENCE, "[Acetyl]-AK[Xlink:DSSO]C_DEK[Xlink:DSSO]R", "PEPTIDE"],
)
def test_round_trip(sequence, reverse):
    tokenizer = XLPeptideTokenizer(residues=RESIDUES, reverse=reverse)

    tokens = tokenizer.tokenize(sequence, add_stop=True)

    assert tokenizer.detokenize(tokens) == [sequence]


def test_reversal_is_per_chain(tokenizer):
    assert tokenizer.split("AC_DE") == ["C", "A", "_", "E", "D"]


def test_separator_has_zero_mass(tokenizer):
    separator = tokenizer.index["_"]
    assert tokenizer.masses[separator].item() == 0.0


def test_cross_linked_mass_adds_two_waters(tokenizer):
    residues = ["P", "E", "K[Xlink:DSSO]", "R", "G", "K[Xlink:DSSO]", "R"]
    residue_mass = sum(tokenizer.residues[r] for r in residues)
    expected = (residue_mass + 2 * H2O) / 3 + PROTON

    calculated = tokenizer.calculate_precursor_ions([XL_SEQUENCE], [3])

    assert calculated.item() == pytest.approx(expected, abs=1e-4)


def test_linear_mass_matches_peptide_tokenizer(tokenizer):
    reference = PeptideTokenizer(residues=RESIDUES, reverse=True)
    expected = reference.calculate_precursor_ions(["PEPTIDEK"], [2])

    calculated = tokenizer.calculate_precursor_ions(["PEPTIDEK"], [2])

    torch.testing.assert_close(calculated, expected)


def test_two_separators_rejected(tokenizer):
    with pytest.raises(ValueError, match="more than one"):
        tokenizer.tokenize("PEK_GKR_AAK")


def test_empty_chain_rejected(tokenizer):
    with pytest.raises(ValueError, match="empty chain"):
        tokenizer.tokenize("PEPTIDE_")


@pytest.fixture
def mskb_tokenizer():
    return MskbXLPeptideTokenizer(
        residues={**RESIDUES, "C[Carbamidomethyl]": 160.030649},
        reverse=True,
    )


def test_mskb_converts_mass_deltas(mskb_tokenizer):
    tokens = mskb_tokenizer.split("SLC+57.021R")
    assert tokens == ["R", "C[Carbamidomethyl]", "L", "S"]


def test_mskb_normalizes_to_proforma(mskb_tokenizer):
    """Both notations of one modification give the same token."""
    delta = mskb_tokenizer.tokenize("SLC+57.021R")
    proforma = mskb_tokenizer.tokenize("SLC[Carbamidomethyl]R")

    torch.testing.assert_close(delta, proforma)


def test_mskb_tokenizes_cross_linked_pair(mskb_tokenizer):
    sequence = "SLC+57.021K[Xlink:DSSO]R_GK[Xlink:DSSO]R"

    tokens = mskb_tokenizer.tokenize(sequence, add_stop=True)

    assert mskb_tokenizer.detokenize(tokens) == [
        "SLC[Carbamidomethyl]K[Xlink:DSSO]R_GK[Xlink:DSSO]R"
    ]


def test_mskb_accepts_proforma_targets(mskb_tokenizer):
    """The MassIVE-KB variant is a superset of the ProForma one."""
    reference = XLPeptideTokenizer(
        residues={**RESIDUES, "C[Carbamidomethyl]": 160.030649},
        reverse=True,
    )

    assert mskb_tokenizer.split(XL_SEQUENCE) == reference.split(XL_SEQUENCE)


def test_mskb_rejects_two_separators(mskb_tokenizer):
    with pytest.raises(ValueError, match="more than one"):
        mskb_tokenizer.tokenize("PEK_GKR_AAK")


def test_caller_residues_not_mutated():
    residues = dict(RESIDUES)
    XLPeptideTokenizer(residues=residues)
    assert residues == RESIDUES

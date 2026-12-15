"""Tests for the cross-linked peptide tokenizer."""

import pyarrow as pa
import pytest
import torch
from depthcharge.constants import H2O, PROTON
from depthcharge.data import CustomField
from depthcharge.tokenizers import PeptideTokenizer

from casanovo.denovo import evaluate
from casanovo.denovo.crosslink import (
    SWAPPED_ANNOTATIONS,
    MskbXLPeptideTokenizer,
    XLAnnotatedSpectrumDataset,
    XLPeptideTokenizer,
    crosslinked_mask,
    mean_token_loss,
    separator_index,
    sequence_losses,
)
from casanovo.denovo.model import Spec2Pep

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


def test_swap_chains(tokenizer):
    assert (
        tokenizer.swap_chains(XL_SEQUENCE)
        == "GK[Xlink:DSSO]R_PEK[Xlink:DSSO]R"
    )


def test_swap_chains_leaves_linear_unchanged(tokenizer):
    assert tokenizer.swap_chains("PEPTIDE") == "PEPTIDE"


def test_swap_chains_rejects_two_separators(tokenizer):
    with pytest.raises(ValueError, match="more than one"):
        tokenizer.swap_chains("PEK_GKR_AAK")


def _batch(tokenizer, sequences, n_peaks=5):
    """A minimal training batch for the given annotations."""
    torch.manual_seed(0)
    tokens = tokenizer.tokenize(sequences, add_stop=True)
    swapped = tokenizer.tokenize(
        [tokenizer.swap_chains(seq) for seq in sequences], add_stop=True
    )
    n_spectra = len(sequences)
    return {
        "mz_array": torch.rand(n_spectra, n_peaks) * 1000,
        "intensity_array": torch.rand(n_spectra, n_peaks),
        "precursor_mz": torch.full((n_spectra,), 500.0),
        "precursor_charge": torch.full((n_spectra,), 2),
        "seq": tokens,
        SWAPPED_ANNOTATIONS: swapped,
    }


def _model(tokenizer):
    """A tiny model, small enough to run on the CPU."""
    torch.manual_seed(0)
    return Spec2Pep(
        dim_model=16,
        n_head=2,
        dim_feedforward=16,
        n_layers=1,
        tokenizer=tokenizer,
    )


def test_dataset_adds_swapped_target(tmp_path, tokenizer):
    mgf_file = tmp_path / "xl.mgf"
    sequences = [XL_SEQUENCE, "PEPTIDE"]
    mgf_file.write_text(
        "".join(
            f"BEGIN IONS\nTITLE=spectrum {i}\nPEPMASS=500.0\nCHARGE=2+\n"
            f"SEQ={sequence}\n100.0 1.0\n200.0 1.0\n300.0 1.0\n"
            "400.0 1.0\n500.0 1.0\nEND IONS\n"
            for i, sequence in enumerate(sequences)
        )
    )

    dataset = XLAnnotatedSpectrumDataset(
        spectra=[mgf_file],
        path=tmp_path / "xl.lance",
        tokenizer=tokenizer,
        annotations="seq",
        batch_size=2,
        parse_kwargs=dict(
            custom_fields=[
                CustomField("seq", lambda x: x["params"]["seq"], pa.string())
            ]
        ),
    )
    batch = next(iter(dataset))

    assert tokenizer.detokenize(batch["seq"]) == sequences
    assert tokenizer.detokenize(batch[SWAPPED_ANNOTATIONS]) == [
        "GK[Xlink:DSSO]R_PEK[Xlink:DSSO]R",
        "PEPTIDE",
    ]


def test_linear_loss_matches_cross_entropy(tokenizer):
    """Without cross-links the loss is Casanovo's token-mean CE."""
    model = _model(tokenizer)
    batch = _batch(tokenizer, ["PEPTIDE", "LESLIEK"])

    loss, linear_loss, xl_loss = model._loss_step(batch, model.val_celoss)

    scores, truth = model._forward_step(batch)
    expected = torch.nn.CrossEntropyLoss(ignore_index=0)(
        scores[:, :-1, :].reshape(-1, model.vocab_size), truth.flatten()
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(linear_loss, expected)
    assert xl_loss is None


def test_loss_invariant_to_chain_order(tokenizer):
    model = _model(tokenizer)
    swapped_sequence = tokenizer.swap_chains(XL_SEQUENCE)

    loss, _, xl_loss = model._loss_step(
        _batch(tokenizer, [XL_SEQUENCE, "PEPTIDE"]), model.val_celoss
    )
    swapped_loss, _, swapped_xl_loss = model._loss_step(
        _batch(tokenizer, [swapped_sequence, "PEPTIDE"]), model.val_celoss
    )

    torch.testing.assert_close(loss, swapped_loss)
    torch.testing.assert_close(xl_loss, swapped_xl_loss)


def _annotated_losses(model, batch):
    """Per-sequence losses of a batch, scored in the annotated order."""
    scores, truth = model._forward_step(batch)
    return sequence_losses(model.val_celoss, scores[:, :-1, :], truth)


def test_crosslinked_loss_takes_the_better_order(tokenizer):
    """A pair is scored in whichever chain order fits better."""
    model = _model(tokenizer)
    sequences = [XL_SEQUENCE, "PEPTIDE"]
    swapped = [tokenizer.swap_chains(sequence) for sequence in sequences]

    # The same spectra, each scored in one fixed order without the swap.
    as_annotated, n_tokens = _annotated_losses(
        model, _batch(tokenizer, sequences)
    )
    as_swapped, _ = _annotated_losses(model, _batch(tokenizer, swapped))
    assert not torch.isclose(as_annotated[0], as_swapped[0]), (
        "the two chain orders score the same, so this model cannot show "
        "that the better one is chosen"
    )

    # Annotate the pair in whichever order the model fits worse, so that
    # the loss can only reach the better one by scoring both orders.
    worse = sequences if as_annotated[0] > as_swapped[0] else swapped
    _, _, xl_loss = model._loss_step(
        _batch(tokenizer, worse), model.val_celoss
    )

    torch.testing.assert_close(
        xl_loss, torch.minimum(as_annotated[0], as_swapped[0]) / n_tokens[0]
    )


def test_mixed_batch_reports_both_splits(tokenizer):
    model = _model(tokenizer)
    batch = _batch(tokenizer, [XL_SEQUENCE, "PEPTIDE"])

    _, linear_loss, xl_loss = model._loss_step(batch, model.val_celoss)

    assert linear_loss is not None
    assert xl_loss is not None


def test_loss_without_swapped_targets(tokenizer):
    """A batch lacking the swapped target is scored as annotated."""
    model = _model(tokenizer)
    batch = _batch(tokenizer, [XL_SEQUENCE, "PEPTIDE"])
    del batch[SWAPPED_ANNOTATIONS]

    loss, _, _ = model._loss_step(batch, model.val_celoss)

    scores, truth = model._forward_step(batch)
    expected = torch.nn.CrossEntropyLoss(ignore_index=0)(
        scores[:, :-1, :].reshape(-1, model.vocab_size), truth.flatten()
    )
    torch.testing.assert_close(loss, expected)


def test_mean_token_loss_of_empty_batch():
    assert (
        mean_token_loss(torch.tensor([]), torch.tensor([], dtype=torch.long))
        is None
    )


def test_crosslinked_mask_without_separator():
    tokenizer = PeptideTokenizer(residues=RESIDUES)
    tokens = tokenizer.tokenize(["PEPTIDE"], add_stop=True)

    assert not crosslinked_mask(tokens, separator_index(tokenizer)).any()


def _finish(reverse, emitted):
    """Run `_finish_beams` on one beam given in emission order."""
    tokenizer = XLPeptideTokenizer(residues=RESIDUES, reverse=reverse)
    model = Spec2Pep(n_beams=1, tokenizer=tokenizer, min_peptide_len=2)
    index = {**tokenizer.index, "$": tokenizer.stop_int}
    tokens = torch.zeros(1, model.max_peptide_len + 1, dtype=torch.int64)
    tokens[0, : len(emitted)] = torch.tensor([index[t] for t in emitted])
    finished, discarded = model._finish_beams(tokens, len(emitted) - 1)
    return tokenizer, tokens, finished[0].item(), discarded[0].item()


@pytest.mark.parametrize("reverse", [True, False])
def test_beam_with_n_term_mod_on_each_chain_kept(reverse):
    sequence = "[Acetyl]-PEK[Xlink:DSSO]R_[Acetyl]-GK[Xlink:DSSO]R"
    tokenizer = XLPeptideTokenizer(residues=RESIDUES, reverse=reverse)
    emitted = tokenizer.split(sequence) + ["$"]

    tokenizer, tokens, finished, discarded = _finish(reverse, emitted)

    assert finished and not discarded
    assert tokenizer.detokenize(tokens) == [sequence]


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "emitted",
    [
        ["P", "E", "_", "G", "[Acetyl]-", "K", "R"],
        ["P", "E", "_", "G", "K", "_", "R"],
        ["_", "P", "E"],
        ["P", "E", "_", "$"],
        ["[Acetyl]-", "_", "P", "E", "$"],
    ],
    ids=[
        "mod-inside-chain",
        "two-separators",
        "separator-first",
        "empty-second-chain",
        "mod-only-chain",
    ],
)
def test_malformed_beam_discarded(reverse, emitted):
    _, _, _, discarded = _finish(reverse, emitted)

    assert discarded


@pytest.mark.parametrize("reverse", [True, False])
def test_unfinished_second_chain_kept(reverse):
    _, _, finished, discarded = _finish(reverse, ["P", "E", "_"])

    assert not finished and not discarded


@pytest.mark.parametrize("reverse", [True, False])
def test_predictions_tokenized_in_sequence_order(reverse):
    """Predicted sequences become tokens, aligned with the spectra."""
    tokenizer = XLPeptideTokenizer(residues=RESIDUES, reverse=reverse)
    model = Spec2Pep(tokenizer=tokenizer)

    tokenized = model._tokenize_predictions([XL_SEQUENCE, None, "PEK"])

    assert tokenized == [
        ["P", "E", "K[Xlink:DSSO]", "R", "_", "G", "K[Xlink:DSSO]", "R"],
        None,
        ["P", "E", "K"],
    ]


def test_crosslink_matches_itself(tokenizer):
    """A cross-link scores as correct against itself.

    Each residue counts once: splitting the sequence string instead
    breaks the linker name into letters, which counts a pair of six
    residues as seventeen amino acids.
    """
    model = Spec2Pep(tokenizer=tokenizer)
    tokens = model._tokenize_predictions([XL_SEQUENCE])

    aa_matches, n_aa_true, n_aa_pred = evaluate.aa_match_batch(
        tokens, tokens, tokenizer.residues
    )

    assert aa_matches[0][1]
    assert n_aa_true == n_aa_pred == 8


def test_wrong_linker_scores_as_wrong():
    """Predicting the wrong cross-linker is wrong at both linked sites."""
    tokenizer = XLPeptideTokenizer(
        residues={**RESIDUES, "K[Xlink:BuUrBu]": 226.137359}, reverse=True
    )
    model = Spec2Pep(tokenizer=tokenizer)
    truth = model._tokenize_predictions([XL_SEQUENCE])
    predicted = model._tokenize_predictions(
        [XL_SEQUENCE.replace("Xlink:DSSO", "Xlink:BuUrBu")]
    )

    aa_matches, _, n_aa_pred = evaluate.aa_match_batch(
        truth, predicted, tokenizer.residues
    )

    assert not aa_matches[0][1]
    # Only the residues before the first linked site still match.
    assert aa_matches[0][0].sum() == 3
    assert n_aa_pred == 8

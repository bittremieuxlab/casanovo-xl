"""Tests for the cross-linked peptide tokenizer."""

import unittest.mock

import numpy as np
import pyarrow as pa
import pytest
import torch
from depthcharge.constants import H2O, PROTON
from depthcharge.data import CustomField
from depthcharge.tokenizers import PeptideTokenizer

from casanovo.config import Config
from casanovo.data import ms_io, psm
from casanovo.data.psm import PepSpecMatch
from casanovo.denovo import evaluate
from casanovo.denovo.crosslink import (
    SWAPPED_ANNOTATIONS,
    MskbXLPeptideTokenizer,
    XLAnnotatedSpectrumDataset,
    XLPeptideTokenizer,
    crosslinked_mask,
    mean_token_loss,
    match_metrics,
    tokenize_predictions,
    separator_index,
    sequence_losses,
)
from casanovo.denovo.model import Spec2Pep
from casanovo.denovo.model_runner import ModelRunner

RESIDUES = {"K[Xlink:DSSO[158]]": 207.096845, "[Acetyl]-": 42.010565}
XL_SEQUENCE = "PEK[Xlink:DSSO[158]]R_GK[Xlink:DSSO[158]]R"
# P E K[Xlink:DSSO[158]] R _ G K[Xlink:DSSO[158]] R
XL_SEQUENCE_TOKENS = 8


@pytest.fixture
def tokenizer():
    return XLPeptideTokenizer(residues=RESIDUES, reverse=True)


@pytest.fixture
def two_linker_tokenizer():
    """A tokenizer that can spell a cross-link with either linker."""
    return XLPeptideTokenizer(
        residues={**RESIDUES, "K[Xlink:BuUrBu[196]]": 226.137359}, reverse=True
    )


def test_linear_target_tokenizes_as_before(tokenizer):
    linear = "[Acetyl]-PEPK[Xlink:DSSO[158]]IDE"
    reference = PeptideTokenizer(residues=RESIDUES, reverse=True)

    expected = reference.tokenize(linear, add_stop=True, to_strings=True)
    actual = tokenizer.tokenize(linear, add_stop=True, to_strings=True)

    assert actual == expected


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "sequence",
    [
        XL_SEQUENCE,
        "[Acetyl]-AK[Xlink:DSSO[158]]C_DEK[Xlink:DSSO[158]]R",
        "PEPTIDE",
    ],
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
    residues = [
        "P",
        "E",
        "K[Xlink:DSSO[158]]",
        "R",
        "G",
        "K[Xlink:DSSO[158]]",
        "R",
    ]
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
    sequence = "SLC+57.021K[Xlink:DSSO[158]]R_GK[Xlink:DSSO[158]]R"

    tokens = mskb_tokenizer.tokenize(sequence, add_stop=True)

    assert mskb_tokenizer.detokenize(tokens) == [
        "SLC[Carbamidomethyl]K[Xlink:DSSO[158]]R_GK[Xlink:DSSO[158]]R"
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
        == "GK[Xlink:DSSO[158]]R_PEK[Xlink:DSSO[158]]R"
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
        "GK[Xlink:DSSO[158]]R_PEK[Xlink:DSSO[158]]R",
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
    sequence = "[Acetyl]-PEK[Xlink:DSSO[158]]R_[Acetyl]-GK[Xlink:DSSO[158]]R"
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
    tokenized = tokenize_predictions(tokenizer, [XL_SEQUENCE, None, "PEK"])

    assert tokenized == [
        [
            "P",
            "E",
            "K[Xlink:DSSO[158]]",
            "R",
            "_",
            "G",
            "K[Xlink:DSSO[158]]",
            "R",
        ],
        None,
        ["P", "E", "K"],
    ]


def test_crosslink_matches_itself(tokenizer):
    """A cross-link scores as correct against itself.

    Each residue counts once: splitting the sequence string instead
    breaks the linker name into letters, which counts a pair of six
    residues as seventeen amino acids.
    """
    tokens = tokenize_predictions(tokenizer, [XL_SEQUENCE])

    aa_matches, n_aa_true, n_aa_pred = evaluate.aa_match_batch(
        tokens, tokens, tokenizer.residues
    )

    assert aa_matches[0][1]
    assert n_aa_true == n_aa_pred == 8


def test_wrong_linker_scores_as_wrong(two_linker_tokenizer):
    """Predicting the wrong cross-linker is wrong at both linked sites."""
    truth = tokenize_predictions(two_linker_tokenizer, [XL_SEQUENCE])
    predicted = tokenize_predictions(
        two_linker_tokenizer,
        [XL_SEQUENCE.replace("Xlink:DSSO[158]", "Xlink:BuUrBu[196]")],
    )

    aa_matches, _, n_aa_pred = evaluate.aa_match_batch(
        truth, predicted, two_linker_tokenizer.residues
    )

    assert not aa_matches[0][1]
    # Only the residues before the first linked site still match.
    assert aa_matches[0][0].sum() == 3
    assert n_aa_pred == 8


SWAPPED_XL_SEQUENCE = "GK[Xlink:DSSO[158]]R_PEK[Xlink:DSSO[158]]R"


def _tokens(tokenizer, sequences):
    """Tokenize sequences the way validation_step does."""
    return tokenize_predictions(tokenizer, sequences)


@pytest.mark.parametrize("reverse", [True, False])
def test_chains_in_either_order_are_correct(reverse):
    """A pair predicted with its chains the other way round is correct."""
    tokenizer = XLPeptideTokenizer(residues=RESIDUES, reverse=reverse)
    true = _tokens(tokenizer, [XL_SEQUENCE])
    predicted = _tokens(tokenizer, [SWAPPED_XL_SEQUENCE])

    # The order the target happens to be annotated in is wrong.
    matches, _, _ = evaluate.aa_match_batch(true, predicted, RESIDUES)
    assert not matches[0][1]

    overall, _, _ = match_metrics(
        true, predicted, tokenizer.residues, tokenizer.separator_token
    )

    assert overall == pytest.approx((1.0, 1.0, 1.0, 1))


def test_linear_scoring_is_unchanged(tokenizer):
    """A tokenizer's linear predictions score as they do upstream."""
    true = _tokens(tokenizer, ["PEPK", "PEPK"])
    predicted = _tokens(tokenizer, ["PEPK", "PEPR"])

    overall, linear, crosslinked = match_metrics(
        true, predicted, tokenizer.residues, tokenizer.separator_token
    )
    expected = evaluate.aa_match_metrics(
        *evaluate.aa_match_batch(true, predicted, tokenizer.residues)
    )

    assert overall == pytest.approx((*expected, 2))
    assert linear == overall
    assert crosslinked is None


def test_missing_prediction_scores_as_wrong(tokenizer):
    """A spectrum beam search could not sequence counts as incorrect."""
    true = _tokens(tokenizer, [XL_SEQUENCE, XL_SEQUENCE])
    predicted = _tokens(tokenizer, [XL_SEQUENCE, None])

    overall, _, crosslinked = match_metrics(
        true, predicted, tokenizer.residues, tokenizer.separator_token
    )

    assert overall == crosslinked
    assert crosslinked == pytest.approx((1.0, 0.5, 0.5, 2))


def test_linear_and_crosslinked_scored_separately(tokenizer):
    """Each group is scored over its own spectra only."""
    true = _tokens(tokenizer, ["PEPK", XL_SEQUENCE, XL_SEQUENCE])
    predicted = _tokens(
        tokenizer, ["PEPK", XL_SEQUENCE, "PEK[Xlink:DSSO[158]]R_R"]
    )

    overall, linear, crosslinked = match_metrics(
        true, predicted, tokenizer.residues, tokenizer.separator_token
    )

    assert linear[2] == pytest.approx(1.0) and linear[3] == 1
    assert crosslinked[2] == pytest.approx(0.5) and crosslinked[3] == 2
    assert overall[2] == pytest.approx(2 / 3) and overall[3] == 3


def test_validation_step_logs_split_precision(tokenizer):
    """Cross-linked and linear precision are logged separately."""
    model = Spec2Pep(
        dim_model=16,
        n_head=2,
        dim_feedforward=16,
        n_layers=1,
        n_beams=1,
        tokenizer=tokenizer,
        calculate_precision=True,
    )
    batch = {
        "mz_array": torch.zeros(2, 5),
        "intensity_array": torch.zeros(2, 5),
        "precursor_mz": torch.tensor([235.63410, 235.63410]),
        "precursor_charge": torch.tensor([2, 2]),
        "seq": tokenizer.tokenize([XL_SEQUENCE, "PEPK"]),
    }

    with unittest.mock.patch.object(model, "log") as mock_log:
        with torch.no_grad():
            model.validation_step(batch, 0)
    logged = {call.args[0] for call in mock_log.call_args_list}

    assert {
        "pep_precision",
        "pep_precision_linear",
        "pep_precision_xl",
        "aa_precision",
        "aa_precision_linear",
        "aa_precision_xl",
    } <= logged


def test_sequencing_metrics_accept_either_chain_order(tokenizer, tiny_config):
    """``casanovo sequence -e`` scores a pair in either chain order."""

    def mock_psm(sequence, index):
        return PepSpecMatch(
            sequence=sequence,
            spectrum_id=("foo", f"index={index}"),
            peptide_score=np.nan,
            charge=-1,
            calc_mz=np.nan,
            exp_mz=np.nan,
            aa_scores=[],
        )

    # The first pair is predicted in the annotated chain order, the
    # second in the opposite one; both are correct.
    true_psms = [
        mock_psm(XL_SEQUENCE, 0),
        mock_psm(XL_SEQUENCE, 1),
        mock_psm("PEPK", 2),
    ]
    with unittest.mock.patch(
        "casanovo.denovo.model_runner.logger"
    ) as mock_logger:
        with ModelRunner(Config(tiny_config)) as runner:
            runner.writer = unittest.mock.MagicMock()
            runner.model = unittest.mock.MagicMock()
            runner.tokenizer = tokenizer
            runner.writer.psms = [
                mock_psm(XL_SEQUENCE, 0),
                mock_psm(SWAPPED_XL_SEQUENCE, 1),
                mock_psm("PEPK", 2),
            ]
            runner.log_metrics(
                [
                    {
                        "peak_file": [psm.spectrum_id[0] for psm in true_psms],
                        "scan_id": [psm.spectrum_id[1] for psm in true_psms],
                        "seq": tokenizer.tokenize(
                            [psm.sequence for psm in true_psms]
                        ),
                    }
                ]
            )

    logged = [call[0] for call in mock_logger.info.call_args_list]
    assert logged[-3][1] == pytest.approx(100)  # Peptide precision.
    # The linear and the cross-linked spectra are reported separately.
    assert [args[1] for args in logged[-2:]] == ["Linear", "Cross-linked"]


# How a cross-link is scored, by example.
#
# The target below is eight tokens long, the separator included:
#
#     P  E  K[Xlink:DSSO[158]]  R  _  G  K[Xlink:DSSO[158]]  R
#
# Tokens are paired by mass, from both ends, so a prediction that is a
# token longer or shorter than the target leaves a position unpaired.
# Amino acid precision is the matched tokens over the *predicted* ones
# and recall is over the target's eight; peptide precision counts only
# pairs that match everywhere.
@pytest.mark.parametrize(
    "prediction, matched, predicted, pep_match",
    [
        pytest.param(XL_SEQUENCE, 8, 8, True, id="exact"),
        # The chains have no order, so naming them the other way round
        # is just as correct.
        pytest.param(SWAPPED_XL_SEQUENCE, 8, 8, True, id="chains-swapped"),
        # G -> A in the second chain: that token, and only it, is lost.
        pytest.param(
            "PEK[Xlink:DSSO[158]]R_AK[Xlink:DSSO[158]]R",
            7,
            8,
            False,
            id="one-residue",
        ),
        # A DSBU-linked lysine carries 19.04 Da more than a DSSO-linked
        # one, half the bridge each. Both linked lysines are wrong, and
        # the extra mass holds the running sums apart until the final
        # R, so five of the eight tokens are lost.
        pytest.param(
            "PEK[Xlink:BuUrBu[196]]R_GK[Xlink:BuUrBu[196]]R",
            3,
            8,
            False,
            id="wrong-linker",
        ),
        # The G moves to the first chain: the separator and the residue
        # trade places, which costs one position.
        pytest.param(
            "PEK[Xlink:DSSO[158]]RG_K[Xlink:DSSO[158]]R",
            7,
            8,
            False,
            id="link-site",
        ),
        # No separator at all: one long chain of seven tokens. Every
        # token it does predict is right, so precision stays at 7/7
        # while recall drops; only peptide precision sees the loss.
        pytest.param(
            "PEK[Xlink:DSSO[158]]RGK[Xlink:DSSO[158]]R",
            7,
            7,
            False,
            id="no-separator",
        ),
        # The second chain loses its G, with the same effect.
        pytest.param(
            "PEK[Xlink:DSSO[158]]R_K[Xlink:DSSO[158]]R",
            7,
            7,
            False,
            id="truncated",
        ),
        # Beam search returned nothing: nothing matches and nothing is
        # predicted, so only recall and peptide precision are affected.
        pytest.param(None, 0, 0, False, id="no-prediction"),
    ],
)
def test_crosslink_scoring_by_example(
    two_linker_tokenizer, prediction, matched, predicted, pep_match
):
    """Score one cross-linked spectrum, counting tokens by hand."""
    overall, linear, crosslinked = match_metrics(
        tokenize_predictions(two_linker_tokenizer, [XL_SEQUENCE]),
        tokenize_predictions(two_linker_tokenizer, [prediction]),
        two_linker_tokenizer.residues,
        two_linker_tokenizer.separator_token,
    )
    aa_precision, aa_recall, pep_precision, n_spectra = overall

    assert aa_precision == pytest.approx(
        matched / predicted if predicted else 0
    )
    assert aa_recall == pytest.approx(matched / XL_SEQUENCE_TOKENS)
    assert pep_precision == pytest.approx(1.0 if pep_match else 0.0)
    assert (n_spectra, linear, crosslinked) == (1, None, overall)


def test_precision_pools_tokens_over_the_batch(two_linker_tokenizer):
    """Precision counts tokens over the batch, not spectra.

    Four copies of the same target, predicted exactly, with the wrong
    linker, without the separator, and not at all. The matched tokens
    are 8 + 3 + 7 + 0 of the 8 + 8 + 7 + 0 predicted, and one of the
    four pairs is right.
    """
    predictions = [
        XL_SEQUENCE,
        "PEK[Xlink:BuUrBu[196]]R_GK[Xlink:BuUrBu[196]]R",
        "PEK[Xlink:DSSO[158]]RGK[Xlink:DSSO[158]]R",
        None,
    ]

    overall, _, crosslinked = match_metrics(
        tokenize_predictions(two_linker_tokenizer, [XL_SEQUENCE] * 4),
        tokenize_predictions(two_linker_tokenizer, predictions),
        two_linker_tokenizer.residues,
        two_linker_tokenizer.separator_token,
    )
    aa_precision, aa_recall, pep_precision, n_spectra = overall

    assert aa_precision == pytest.approx(18 / 23)
    assert aa_recall == pytest.approx(18 / (4 * XL_SEQUENCE_TOKENS))
    assert pep_precision == pytest.approx(1 / 4)
    assert (n_spectra, crosslinked) == (4, overall)
    # Averaging the four spectra's own precisions would give 0.59.
    assert aa_precision != pytest.approx((1 + 3 / 8 + 1 + 0) / 4)


def _psm(sequence):
    """A PSM with placeholder values for everything but the sequence."""
    return PepSpecMatch(
        sequence=sequence,
        spectrum_id=("test.mgf", "0"),
        peptide_score=1.0,
        charge=3,
        calc_mz=100.0,
        exp_mz=100.0,
        aa_scores=[0.5] * 9,
    )


def test_psm_separator_matches_tokenizer():
    assert psm.CHAIN_SEPARATOR == XLPeptideTokenizer.separator_token


def test_psm_pair_aa_sequence_keeps_separator():
    pair = _psm("PEK[Xlink:DSSO[158]]R_GK[Xlink:DSSO[158]]R")
    assert pair.aa_sequence == "PEKR_GKR"


def test_psm_pair_modification_positions_span_the_separator():
    pair = _psm("PEK[Xlink:DSSO[158]]R_GK[Xlink:BuUrBu[196]]M[Oxidation]R")
    assert pair.modifications == (
        "3-Xlink:DSSO[158] (K):UNIMOD:1896; "
        "7-Xlink:BuUrBu[196] (K):UNIMOD:1899; "
        "8-Oxidation (M):UNIMOD:35"
    )


def test_psm_pair_n_terminal_mod_on_second_chain():
    # Like position 0 for the first chain, the second chain's N-terminus
    # sits just before its first residue: here the separator, position 5.
    pair = _psm("PEK[Xlink:DSSO[158]]R_[Acetyl]-GK[Xlink:DSSO[158]]R")
    assert pair.modifications.split("; ")[1] == "5-Acetyl (N-term):UNIMOD:1"


def test_default_crosslink_tokens_resolve_to_unimod():
    expected = {
        "K[Xlink:DSSO[158]]": "UNIMOD:1896",
        "K[Xlink:BuUrBu[196]]": "UNIMOD:1899",
    }
    crosslink_tokens = [
        token for token in Config().residues if "Xlink:" in token
    ]
    assert sorted(crosslink_tokens) == sorted(expected)
    for token, accession in expected.items():
        modifications = _psm(f"PE{token}R").modifications
        assert modifications.endswith(f"(K):{accession}")


def test_mztab_save_with_crosslinked_pair(tiny_config, tmp_path):
    file = tmp_path / "test.mztab"
    writer = ms_io.MztabWriter(file)
    writer.set_metadata(Config(tiny_config))
    writer.set_ms_run(["test.mgf"])
    writer.psms = [_psm("PEK[Xlink:DSSO[158]]R_GK[Xlink:DSSO[158]]R")]
    writer.save()

    psm_rows = [
        line.split("\t")
        for line in file.read_text().splitlines()
        if line.startswith("PSM\t")
    ]
    assert len(psm_rows) == 1
    assert psm_rows[0][1] == "PEKR_GKR"

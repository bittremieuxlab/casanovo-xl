"""Tokenization, training and scoring of cross-linked peptide pairs."""

from collections.abc import Iterable

import pyarrow as pa
import torch
from depthcharge import utils
from depthcharge.constants import H2O, PROTON
from depthcharge.data import AnnotatedSpectrumDataset
from depthcharge.primitives import Peptide
from depthcharge.tokenizers import PeptideTokenizer

from . import evaluate


class XLPeptideTokenizer(PeptideTokenizer):
    """A tokenizer for linear and cross-linked ProForma peptides.

    A cross-linked target is two ProForma chains joined by the
    separator, e.g. ``PEK[Xlink:DSSO[158]]R_GK[Xlink:DSSO[158]]R``.
    Each chain is parsed by the inherited ProForma parser, and the
    separator is a vocabulary token of mass 0. The linker mass is
    carried by the cross-linked residue tokens, half on each chain. A
    target without a separator is tokenized exactly as by
    ``PeptideTokenizer``.

    Parameters
    ----------
    residues : dict[str, float], optional
        Residues and modifications to add to the vocabulary beyond the
        standard 20 amino acids. The separator is added automatically.
    replace_isoleucine_with_leucine : bool, optional
        Replace I with L residues.
    reverse : bool, optional
        Reverse each chain for tokenization, C-terminus to N-terminus.
        Chain order is kept.
    start_token : str, optional
        The start token to use.
    stop_token : str, optional
        The stop token to use.
    """

    separator_token = "_"

    def __init__(
        self,
        residues: dict[str, float] | None = None,
        replace_isoleucine_with_leucine: bool = False,
        reverse: bool = False,
        start_token: str | None = None,
        stop_token: str | None = "$",
    ) -> None:
        residues = dict(residues) if residues is not None else {}
        residues[self.separator_token] = 0.0
        super().__init__(
            residues=residues,
            replace_isoleucine_with_leucine=replace_isoleucine_with_leucine,
            reverse=reverse,
            start_token=start_token,
            stop_token=stop_token,
        )

    def split(self, sequence: str) -> list[str]:
        """Split a linear or cross-linked peptide sequence into tokens.

        Parameters
        ----------
        sequence : str
            One ProForma peptide, or two joined by the separator.

        Returns
        -------
        list[str]
            The tokens of each chain, with the separator between them.
            When ``reverse`` is set, each chain is reversed on its own.

        Raises
        ------
        ValueError
            If the sequence has more than one separator or an empty
            chain.
        """
        chains = sequence.split(self.separator_token)
        if len(chains) > 2:
            raise ValueError(
                f"Sequence {sequence} contains more than one "
                f"'{self.separator_token}' separator; a cross-linked "
                "peptide pair has exactly two chains."
            )
        if any(not chain for chain in chains):
            raise ValueError(
                f"Sequence {sequence} has an empty chain; write a "
                "cross-linked pair as two peptides joined by "
                f"'{self.separator_token}'."
            )
        tokens = super().split(chains[0])
        for chain in chains[1:]:
            tokens += [self.separator_token] + super().split(chain)
        return tokens

    def swap_chains(self, sequence: str) -> str:
        """Exchange the two chains of a cross-linked sequence.

        Parameters
        ----------
        sequence : str
            One ProForma peptide, or two joined by the separator.

        Returns
        -------
        str
            The sequence with its chains exchanged. A sequence without
            a separator is returned unchanged.

        Raises
        ------
        ValueError
            If the sequence has more than one separator.
        """
        chains = sequence.split(self.separator_token)
        if len(chains) > 2:
            raise ValueError(
                f"Sequence {sequence} contains more than one "
                f"'{self.separator_token}' separator; a cross-linked "
                "peptide pair has exactly two chains."
            )
        return self.separator_token.join(reversed(chains))

    def detokenize(
        self,
        tokens: torch.Tensor,
        join: bool = True,
        trim_start_token: bool = True,
        trim_stop_token: bool = True,
    ) -> list[str] | list[list[str]]:
        """Retrieve sequences from tokens, keeping the chain order.

        Parameters
        ----------
        tokens : torch.Tensor of shape (n_sequences, max_length)
            The zero-padded tensor of integerized tokens to decode.
        join : bool, optional
            Join tokens into strings?
        trim_start_token : bool, optional
            Remove the start token from the beginning of a sequence.
        trim_stop_token : bool, optional
            Remove the stop token and anything following it.

        Returns
        -------
        list[str] or list[list[str]]
            The decoded sequences each as a string or list of strings.
        """
        # Skip PeptideTokenizer.detokenize: it reverses the whole token
        # list, which would also swap the two chains.
        decoded = super(PeptideTokenizer, self).detokenize(
            tokens=tokens,
            join=False,
            trim_start_token=trim_start_token,
            trim_stop_token=trim_stop_token,
        )
        if self.reverse:
            decoded = [self._reverse_chains(seq) for seq in decoded]
        if join:
            decoded = ["".join(seq) for seq in decoded]
        return decoded

    def _reverse_chains(self, tokens: list[str]) -> list[str]:
        """Reverse each chain of a token list, keeping chain order."""
        reversed_tokens, chain = [], []
        for token in tokens:
            if token == self.separator_token:
                reversed_tokens += chain[::-1] + [token]
                chain = []
            else:
                chain.append(token)
        return reversed_tokens + chain[::-1]

    def calculate_precursor_ions(
        self,
        tokens: torch.Tensor | Iterable[str],
        charges: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate the m/z for precursor ions, one water per chain.

        Parameters
        ----------
        tokens : torch.Tensor of shape (n_sequences, len_seq)
            The tokens corresponding to the peptide sequences.
        charges : torch.Tensor of shape (n_sequences,)
            The charge state for each sequence.

        Returns
        -------
        torch.Tensor
            The monoisotopic m/z for each charged sequence.
        """
        if isinstance(tokens[0], str):
            tokens = self.tokenize(utils.listify(tokens))

        if not isinstance(charges, torch.Tensor):
            charges = torch.tensor(charges)
            if not charges.shape:
                charges = charges[None]

        separator = self.index[self.separator_token]
        n_chains = 1 + (tokens == separator).sum(dim=1)
        masses = self.masses[tokens].sum(dim=1) + n_chains * H2O
        return (masses / charges) + PROTON


class MskbXLPeptideTokenizer(XLPeptideTokenizer):
    """A cross-link tokenizer for MassIVE-KB peptide annotations.

    MassIVE-KB writes modifications as mass deltas, e.g. ``C+57.021``
    and ``M+15.995``, which ProForma does not accept. Each chain is
    rewritten to ProForma names before parsing, so a modification
    written either way yields the same vocabulary token. A chain already
    written as ProForma is left unchanged, which makes this tokenizer
    accept everything ``XLPeptideTokenizer`` does.

    Only the eight modifications of ``depthcharge.primitives``'
    ``MSKB_TO_UNIMOD`` are converted; any other mass delta reaches the
    ProForma parser unchanged and raises there.

    MassIVE-KB annotations describe linear peptides, so a cross-linked
    chain never arrives as a mass delta: cross-links are written in
    ProForma whichever tokenizer reads them.
    """

    _parse_peptide = Peptide.from_massivekb


SWAPPED_ANNOTATIONS = "seq_swapped"


class XLAnnotatedSpectrumDataset(AnnotatedSpectrumDataset):
    """An annotated spectrum dataset that also stores the swapped target.

    Besides the tokenized annotation, each batch carries
    ``seq_swapped``: the same annotation with the two cross-linked
    chains exchanged. The permutation-invariant loss scores both and
    keeps the better one. For a linear annotation the swapped target is
    identical to the original.

    The tokenizer must be an :class:`XLPeptideTokenizer`.
    """

    def _to_tensor(
        self,
        batch: pa.RecordBatch,
        **ignored: dict,
    ) -> dict:
        """Convert a record batch to tensors, adding the swapped target.

        Parameters
        ----------
        batch : pyarrow.RecordBatch
            The batch of data.
        **ignored : dict
            Ignored keyword arguments, for compatibility with pylance.

        Returns
        -------
        dict
            The batch of data, with the annotations tokenized under
            ``annotations`` and their chain-swapped counterparts under
            ``seq_swapped``.
        """
        # Skip AnnotatedSpectrumDataset._to_tensor, which replaces the
        # annotation strings with tokens before they can be swapped.
        batch = super(AnnotatedSpectrumDataset, self)._to_tensor(batch)
        sequences = batch[self.annotations]
        swapped = [self.tokenizer.swap_chains(seq) for seq in sequences]
        tokenize_kwargs = dict(
            add_start=self.tokenizer.start_token is not None,
            add_stop=self.tokenizer.stop_token is not None,
        )
        batch[self.annotations] = self.tokenizer.tokenize(
            sequences, **tokenize_kwargs
        )
        batch[SWAPPED_ANNOTATIONS] = self.tokenizer.tokenize(
            swapped, **tokenize_kwargs
        )
        return batch


def separator_index(tokenizer: PeptideTokenizer) -> int | None:
    """The vocabulary index of the chain separator, if there is one.

    Parameters
    ----------
    tokenizer : PeptideTokenizer
        The tokenizer whose vocabulary to look in.

    Returns
    -------
    int or None
        The index of the separator token, or ``None`` for a tokenizer
        that does not know about cross-links.
    """
    if not isinstance(tokenizer, XLPeptideTokenizer):
        return None
    return tokenizer.index[tokenizer.separator_token]


def separator_token(tokenizer: PeptideTokenizer) -> str | None:
    """The chain separator of a tokenizer, if it has one.

    Parameters
    ----------
    tokenizer : PeptideTokenizer
        The tokenizer whose vocabulary to look in.

    Returns
    -------
    str or None
        The separator token, or ``None`` for a tokenizer that does not
        know about cross-links.
    """
    if not isinstance(tokenizer, XLPeptideTokenizer):
        return None
    return tokenizer.separator_token


def crosslinked_mask(
    tokens: torch.Tensor, separator: int | None
) -> torch.Tensor:
    """Which target sequences hold a chain separator.

    Parameters
    ----------
    tokens : torch.Tensor of shape (n_sequences, len_seq)
        The tokenized targets.
    separator : int or None
        The separator's vocabulary index, or ``None`` when the
        vocabulary has none.

    Returns
    -------
    torch.Tensor of shape (n_sequences,)
        A boolean mask, true for a cross-linked target.
    """
    if separator is None:
        return torch.zeros(len(tokens), dtype=torch.bool, device=tokens.device)
    return (tokens == separator).any(dim=1)


def sequence_losses(
    loss_fn: torch.nn.Module, scores: torch.Tensor, truth: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum the token losses of each sequence.

    Parameters
    ----------
    loss_fn : torch.nn.Module
        A loss function with ``reduction="none"``, which gives zero for
        a padded position.
    scores : torch.Tensor of shape (n_sequences, len_seq, n_tokens)
        The predicted token scores, already aligned with ``truth``.
    truth : torch.Tensor of shape (n_sequences, len_seq)
        The target tokens, zero-padded.

    Returns
    -------
    losses : torch.Tensor of shape (n_sequences,)
        The summed token loss of each sequence.
    n_tokens : torch.Tensor of shape (n_sequences,)
        The number of non-padding tokens in each sequence.
    """
    token_losses = loss_fn(
        scores.reshape(-1, scores.shape[-1]), truth.flatten()
    )
    return token_losses.view(truth.shape).sum(dim=1), (truth != 0).sum(dim=1)


def mean_token_loss(
    losses: torch.Tensor, n_tokens: torch.Tensor
) -> torch.Tensor | None:
    """Average per-sequence losses over their tokens.

    Weighting by token count rather than by sequence keeps the value
    identical to Casanovo's token-mean cross-entropy.

    Parameters
    ----------
    losses : torch.Tensor of shape (n_sequences,)
        The summed token loss of each sequence.
    n_tokens : torch.Tensor of shape (n_sequences,)
        The number of non-padding tokens in each sequence.

    Returns
    -------
    torch.Tensor or None
        The mean loss per token, or ``None`` if there are no tokens.
    """
    total_tokens = n_tokens.sum()
    if total_tokens == 0:
        return None
    return losses.sum() / total_tokens


def chain_start_mask(
    tokens: torch.Tensor,
    final_pos: torch.Tensor,
    separator: int | None,
    reverse: bool,
) -> torch.Tensor:
    """Where in each beam an N-terminal modification may sit.

    A chain's N-terminus is emitted first by an unreversed tokenizer and
    last by a reversed one, so the valid positions are the beam's first
    token and the token after a separator, or its last token and the
    token before a separator.

    Parameters
    ----------
    tokens : torch.Tensor of shape (n_beams, max_length)
        The predicted tokens, zero-padded beyond the current step.
    final_pos : torch.Tensor of shape (n_beams,)
        The position of each beam's last residue, before any stop token.
    separator : int or None
        The separator's vocabulary index, or ``None`` when the
        vocabulary has none.
    reverse : bool
        Whether the tokenizer emits each chain C-terminus first.

    Returns
    -------
    torch.Tensor of shape (n_beams, max_length)
        A boolean mask, true where a chain's N-terminus is.
    """
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    if reverse:
        is_start = positions == final_pos.unsqueeze(1)
    else:
        is_start = (positions == 0).expand_as(tokens).clone()
    if separator is not None:
        is_separator = tokens == separator
        if reverse:
            is_start[:, :-1] |= is_separator[:, 1:]
        else:
            is_start[:, 1:] |= is_separator[:, :-1]
    return is_start


def malformed_pairs(
    tokens: torch.Tensor,
    separator: int | None,
    is_residue: torch.Tensor,
    finished: torch.Tensor,
) -> torch.Tensor:
    """Which beams can no longer be read back as a peptide pair.

    A beam is malformed once it holds a second separator, once the
    separator follows a chain without residues, or when it finishes
    with no residues after the separator. ``XLPeptideTokenizer.split``
    rejects each of these.

    Parameters
    ----------
    tokens : torch.Tensor of shape (n_beams, max_length)
        The predicted tokens, zero-padded beyond the current step.
    separator : int or None
        The separator's vocabulary index, or ``None`` when the
        vocabulary has none.
    is_residue : torch.Tensor of shape (n_beams, max_length)
        True for an amino acid token: not padding, stop, separator or
        N-terminal modification.
    finished : torch.Tensor of shape (n_beams,)
        True for a beam that has just emitted the stop token.

    Returns
    -------
    torch.Tensor of shape (n_beams,)
        A boolean mask, true for a beam to discard.
    """
    if separator is None:
        return torch.zeros(len(tokens), dtype=torch.bool, device=tokens.device)
    is_separator = tokens == separator
    has_separator = is_separator.any(dim=1)
    # The residues before a position, which for the first separator
    # are the residues of the first chain.
    residues_before = is_residue.cumsum(dim=1) - is_residue.long()
    first_separator = is_separator.long().argmax(dim=1, keepdim=True)
    first_chain = residues_before.gather(1, first_separator).squeeze(1)
    second_chain = is_residue.sum(dim=1) - first_chain
    return has_separator & (
        (is_separator.sum(dim=1) > 1)
        | (first_chain == 0)
        | (finished & (second_chain == 0))
    )


def tokenize_predictions(
    tokenizer: PeptideTokenizer, peptides: list[str | None]
) -> list[list[str] | None]:
    """Split predicted peptide sequences into their tokens.

    Passing strings to the evaluation functions instead would split
    them on capital letters, which breaks modification names and the
    chain separator apart.

    Parameters
    ----------
    tokenizer : PeptideTokenizer
        The tokenizer whose vocabulary the sequences are written in.
    peptides : list[str or None]
        The predicted peptide sequences, with ``None`` for a spectrum
        without a prediction.

    Returns
    -------
    list[list[str] or None]
        The tokens of each peptide, in sequence order, with ``None``
        kept in place so predictions stay aligned with the spectra.
    """
    predicted = [peptide for peptide in peptides if peptide is not None]
    if not predicted:
        return list(peptides)
    # Detokenizing the tokenized sequences, rather than reversing the
    # tokens of a reversed tokenizer, keeps the two chains of a
    # cross-link in the order they were predicted in.
    tokenized = iter(
        tokenizer.detokenize(tokenizer.tokenize(predicted), join=False)
    )
    return [
        None if peptide is None else next(tokenized) for peptide in peptides
    ]


def swap_chain_tokens(
    tokens: list[str] | None, separator: str | None
) -> list[str] | None:
    """Exchange the two chains of a tokenized cross-link.

    Parameters
    ----------
    tokens : list[str] or None
        The tokens of one sequence, in sequence order.
    separator : str or None
        The separator token, or ``None`` when the vocabulary has none.

    Returns
    -------
    list[str] or None
        The tokens with their chains exchanged. Tokens without a
        separator are returned unchanged.
    """
    if tokens is None or separator is None or separator not in tokens:
        return tokens
    split_at = tokens.index(separator)
    return tokens[split_at + 1 :] + [separator] + tokens[:split_at]


def _is_better(
    matches: tuple[Iterable[bool], bool], than: tuple[Iterable[bool], bool]
) -> bool:
    """Whether one chain order scores better than the other."""
    if matches[1] != than[1]:
        return matches[1]
    return matches[0].sum() > than[0].sum()


def _group_metrics(
    matches: list[tuple[Iterable[bool], bool]],
    peptides_true: list[list[str] | None],
    peptides_pred: list[list[str] | None],
    in_group: list[bool],
) -> tuple[float, float, float, int] | None:
    """Score one group of spectra, or ``None`` if the group is empty."""
    if not any(in_group):
        return None
    n_aa = [
        sum(
            len(tokens) if tokens is not None else 0
            for tokens, keep in zip(peptides, in_group)
            if keep
        )
        for peptides in (peptides_true, peptides_pred)
    ]
    return (
        *evaluate.aa_match_metrics(
            [match for match, keep in zip(matches, in_group) if keep], *n_aa
        ),
        sum(in_group),
    )


def match_metrics(
    peptides_true: list[list[str] | None],
    peptides_pred: list[list[str] | None],
    aa_dict: dict[str, float],
    separator: str | None,
) -> tuple[tuple[float, float, float, int] | None, ...]:
    """Score predictions, taking a cross-link in either chain order.

    The two chains of a cross-link have no intrinsic order, so a
    prediction that names them the other way round is correct. Each
    cross-linked target is therefore scored against both of its chain
    orders and the better score is kept, mirroring how the training
    loss treats the two orders.

    Parameters
    ----------
    peptides_true : list[list[str] or None]
        The tokens of each target sequence, in sequence order.
    peptides_pred : list[list[str] or None]
        The tokens predicted for each spectrum, ``None`` where beam
        search returned nothing.
    aa_dict : dict[str, float]
        The mass of each token.
    separator : str or None
        The separator token, or ``None`` when the vocabulary has none.

    Returns
    -------
    tuple
        For all spectra, the linear ones and the cross-linked ones:
        amino acid precision, amino acid recall, peptide precision, and
        the number of spectra scored. A group without spectra gives
        ``None``.
    """
    matches, *_ = evaluate.aa_match_batch(
        peptides_true, peptides_pred, aa_dict
    )
    is_crosslinked = [
        tokens is not None and separator is not None and separator in tokens
        for tokens in peptides_true
    ]
    if any(is_crosslinked):
        swapped = [i for i, is_xl in enumerate(is_crosslinked) if is_xl]
        swapped_matches, *_ = evaluate.aa_match_batch(
            [swap_chain_tokens(peptides_true[i], separator) for i in swapped],
            [peptides_pred[i] for i in swapped],
            aa_dict,
        )
        for i, match in zip(swapped, swapped_matches):
            if _is_better(match, matches[i]):
                matches[i] = match
    groups = (
        [True] * len(matches),
        [not is_xl for is_xl in is_crosslinked],
        is_crosslinked,
    )
    return tuple(
        _group_metrics(matches, peptides_true, peptides_pred, group)
        for group in groups
    )

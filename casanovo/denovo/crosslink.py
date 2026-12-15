"""Tokenization of cross-linked peptide pairs."""

from collections.abc import Iterable

import torch
from depthcharge import utils
from depthcharge.constants import H2O, PROTON
from depthcharge.primitives import Peptide
from depthcharge.tokenizers import PeptideTokenizer


class XLPeptideTokenizer(PeptideTokenizer):
    """A tokenizer for linear and cross-linked ProForma peptides.

    A cross-linked target is two ProForma chains joined by the
    separator, e.g. ``PEK[Xlink:DSSO]R_GK[Xlink:DSSO]R``. Each chain is
    parsed by the inherited ProForma parser, and the separator is a
    vocabulary token of mass 0. The linker mass is carried by the
    cross-linked residue tokens, half on each chain. A target without a
    separator is tokenized exactly as by ``PeptideTokenizer``.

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

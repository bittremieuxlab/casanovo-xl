"""Peptide spectrum match dataclass."""

import dataclasses
from typing import Iterable, Optional, Tuple

import spectrum_utils.proforma

# Joins the two chains of a cross-linked pair. This equals
# `XLPeptideTokenizer.separator_token`, which cannot be imported here
# without a circular import.
CHAIN_SEPARATOR = "_"


@dataclasses.dataclass
class PepSpecMatch:
    """
    Peptide Spectrum Match (PSM) dataclass

    Parameters
    ----------
    sequence : str
        The amino acid sequence of the peptide.
    spectrum_id : Tuple[str, str]
        A tuple containing the spectrum identifier in the form
        (spectrum file name, spectrum file idx).
    peptide_score : float
        Score of the match between the full peptide sequence and the
        spectrum.
    charge : int
        The precursor charge state of the peptide ion observed in the
        spectrum.
    calc_mz : float
        The calculated mass-to-charge ratio (m/z) of the peptide based
        on its sequence and charge state.
    exp_mz : float
        The observed (experimental) precursor mass-to-charge ratio (m/z)
        of the peptide as detected in the spectrum.
    aa_scores : Iterable[float]
        A list of scores for individual amino acids in the peptide
        sequence, where len(aa_scores) == len(sequence).
    protein : str
        Protein associated with the peptide sequence (for db mode).
    """

    sequence: str
    spectrum_id: Tuple[str, str]
    peptide_score: float
    charge: int
    calc_mz: float
    exp_mz: float
    aa_scores: Iterable[float]
    protein: str = "null"

    # Private properties to handle proteoform caching
    _proteoform_sequence: Optional[str] = dataclasses.field(
        init=False, default=None
    )
    _cache_proteoforms: Optional[list[spectrum_utils.proforma.Proteoform]] = (
        dataclasses.field(init=False, default=None, repr=False, compare=False)
    )

    @staticmethod
    def _get_mod_string(
        mod: spectrum_utils.proforma.Modification,
        aa_seq: str,
        offset: int = 0,
    ) -> str:
        """
        Format a ProForma modification into an mzTab-style string.

        Parameters
        ----------
        mod : spectrum_utils.proforma.Modification
            A modification object from the parsed ProForma sequence.
        aa_seq : str
            The unmodified amino acid sequence with modifications stripped
        offset : int
            Index in ``aa_seq`` where the modification's chain starts.

        Returns
        -------
        str
            The mzTab-formatted modification string.
        """
        if mod.position == "N-term":
            pos = offset
            residue = "N-term"
        else:
            pos = offset + mod.position + 1
            residue = aa_seq[offset + mod.position]

        for src in mod.source or []:
            if hasattr(src, "accession"):
                return f"{pos}-{src.name} ({residue}):{src.accession}"

        return f"{pos}-[{mod.mass:+.4f}]"

    @property
    def _proteoforms(self) -> list[spectrum_utils.proforma.Proteoform]:
        """
        Parsed ProForma representation of each chain of the sequence.

        A cross-linked pair is parsed chain by chain, because the chain
        separator is not ProForma.

        Returns
        -------
        list[spectrum_utils.proforma.Proteoform]
            One parsed object per chain; a single one for a linear
            peptide.
        """
        if self._proteoform_sequence != self.sequence:
            self._proteoform_sequence = self.sequence
            self._cache_proteoforms = [
                spectrum_utils.proforma.parse(chain)[0]
                for chain in self.sequence.split(CHAIN_SEPARATOR)
            ]

        return self._cache_proteoforms

    @property
    def aa_sequence(self) -> str:
        """
        Plain amino-acid sequence with all ProForma modifications removed.

        Returns
        -------
        str
            The peptide sequence stripped of modification annotations,
            with the chains of a cross-linked pair joined by the
            separator.
        """
        return CHAIN_SEPARATOR.join(
            proteoform.sequence for proteoform in self._proteoforms
        )

    @property
    def modifications(self) -> str:
        """
        mzTab-formatted modification string.

        Positions index into ``aa_sequence``, so a modification on the
        second chain of a pair counts the first chain and the separator.

        Returns
        -------
        str
            A comma-delimited list of modifications, as mzTab
            specifies (e.g.,
            ``"0-Acetyl (N-term):MOD:00000,5-[+15.9949]"``).
            Returns ``"null"`` if the peptide has no modifications.
        """
        aa_seq = self.aa_sequence
        mod_strings, offset = [], 0
        for proteoform in self._proteoforms:
            for mod in proteoform.modifications or []:
                mod_strings.append(self._get_mod_string(mod, aa_seq, offset))
            offset += len(proteoform.sequence) + 1

        return ",".join(mod_strings) if mod_strings else "null"

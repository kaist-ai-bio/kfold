# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict JSON/YAML query schema. See docs/inference.md for the input format."""

import dataclasses
import json
import os
import re
from collections.abc import Set
from pathlib import Path
from typing import ClassVar

import yaml
from atlasfold.data.template_input import TemplateInput
from rdkit import Chem

import kfold.constants as C

RESIDUE_CODES = {
    C.ChainType.PROTEIN: C.residue.PROTEIN_ONE_TO_THREE,
    C.ChainType.RNA: C.residue.RNA_ONE_TO_THREE,
    C.ChainType.DNA: C.residue.DNA_ONE_TO_THREE,
}


def _check_fields(data: dict, required: set[str], optional: set[str]) -> None:
    """Reject malformed mappings, unknown fields, missing fields, and explicit nulls."""
    if not isinstance(data, dict) or any(not isinstance(key, str) for key in data):
        raise ValueError("Expected a mapping with string keys.")
    if missing := required - data.keys():
        raise ValueError(f"Missing required fields: {sorted(missing)}.")
    if unknown := data.keys() - required - optional:
        raise ValueError(f"Unknown fields: {sorted(unknown)}.")
    if any(value is None for value in data.values()):
        raise ValueError("Omit optional fields instead of setting them to null.")


def _validate_ids(ids: list[str]) -> None:
    if not isinstance(ids, list) or not ids:
        raise ValueError("'id' must be a non-empty list of chain IDs.")
    for chain_id in ids:
        if not isinstance(chain_id, str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_]*", chain_id
        ):
            raise ValueError(
                f"Invalid chain ID: {chain_id!r}. "
                "Use letters, digits, and underscores; start with a letter."
            )
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate chain IDs: {ids}.")


def _validate_ccd(code: str) -> None:
    if not isinstance(code, str) or not re.fullmatch(r"[A-Z0-9]+", code):
        raise ValueError(f"Invalid CCD code: {code!r}. Use uppercase letters and digits.")


@dataclasses.dataclass(kw_only=True)
class Modification:
    index: int
    ccd: str

    def __post_init__(self) -> None:
        if type(self.index) is not int or self.index < 1:
            raise ValueError(
                "Modification residue index must be a positive, 1-based integer."
            )
        _validate_ccd(self.ccd)


def _validate_polymer(
    sequence: str, modifications: list[Modification], ctype: C.ChainType
) -> None:
    if not isinstance(sequence, str) or not sequence:
        raise ValueError("Polymer sequence must be a non-empty string.")
    if invalid := set(sequence) - RESIDUE_CODES[ctype].keys():
        raise ValueError(f"Invalid residues for {ctype.name}: {sorted(invalid)}.")
    if not isinstance(modifications, list):
        raise ValueError("'modifications' must be a list of Modification objects.")
    residue_indices = set()
    for modification in modifications:
        if not isinstance(modification, Modification):
            raise ValueError("'modifications' must contain Modification objects.")
        if modification.index > len(sequence):
            raise ValueError(
                f"Modification residue index {modification.index} exceeds "
                f"sequence length {len(sequence)}."
            )
        if modification.index in residue_indices:
            raise ValueError(
                f"Duplicate modification residue index: {modification.index}."
            )
        residue_indices.add(modification.index)


def _ccd_sequence(
    sequence: str, modifications: list[Modification], ctype: C.ChainType
) -> list[str]:
    codes = [RESIDUE_CODES[ctype][residue] for residue in sequence]
    for modification in modifications:
        codes[modification.index - 1] = modification.ccd
    return codes


def _validate_structures(apo: list[Path] | None, prior: list[Path] | None) -> None:
    """Python objects hold absolute Paths; parsing resolves serialized strings."""
    if prior is not None and apo is None:
        raise ValueError("'prior' requires provided 'apo' structures.")
    for field, paths in (("apo", apo), ("prior", prior)):
        if paths is None:
            continue
        if not isinstance(paths, list) or not paths:
            raise ValueError(f"'{field}' must be a non-empty list of absolute Paths.")
        for path in paths:
            if not isinstance(path, Path) or not path.is_absolute():
                raise ValueError(f"'{field}' must contain absolute Paths, got: {path!r}.")
            if not path.is_file():
                raise FileNotFoundError(
                    f"'{field}' structure file does not exist: {path}."
                )
        if len({path.resolve() for path in paths}) != len(paths):
            raise ValueError(f"Duplicate structure path in '{field}'.")


@dataclasses.dataclass(kw_only=True)
class Template:
    path: Path
    chain_id: str | None = None
    query_indices: list[int] | None = None
    template_indices: list[int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise ValueError(f"'path' must be an absolute Path, got: {self.path!r}.")
        if not self.path.is_file():
            raise FileNotFoundError(f"Template file does not exist: {self.path}.")
        self.to_atlasfold()

    def to_atlasfold(self) -> TemplateInput:
        """Convert to AtlasFold's TemplateInput."""
        return TemplateInput(
            path=self.path,
            chain_id=self.chain_id,
            query_indices=self.query_indices,
            template_indices=self.template_indices,
        )


def _validate_template_inputs(
    apo: list[Path] | None,
    *chains: tuple[list[Template] | None, Path | None, int, str],
) -> None:
    """Validate per-chain template/MSA inputs and conflicts with provided apo."""
    for templates, msa, sequence_length, suffix in chains:
        templates_field = f"templates{suffix}"
        msa_field = f"msa{suffix}"
        if apo is not None and (templates is not None or msa is not None):
            raise ValueError(
                f"'apo' cannot be combined with '{templates_field}' or '{msa_field}'."
            )
        if templates is not None and msa is not None:
            raise ValueError(
                f"'{templates_field}' and '{msa_field}' are mutually exclusive."
            )
        if templates is not None:
            if not isinstance(templates, list) or any(
                not isinstance(t, Template) for t in templates
            ):
                raise ValueError(
                    f"'{templates_field}' must be a list of Template objects."
                )
            for template in templates:
                if (
                    template.query_indices is not None
                    and template.query_indices[-1] >= sequence_length
                ):
                    raise ValueError(
                        f"'{templates_field}' query_indices exceed sequence length "
                        f"{sequence_length}."
                    )
        if msa is not None:
            if not isinstance(msa, Path) or not msa.is_absolute():
                raise ValueError(f"'{msa_field}' must be an absolute Path, got: {msa!r}.")
            if not msa.is_file():
                raise FileNotFoundError(f"'{msa_field}' file does not exist: {msa}.")


@dataclasses.dataclass(kw_only=True)
class BaseSequence:
    id: list[str]
    description: str | None = None

    def __post_init__(self) -> None:
        _validate_ids(self.id)
        if self.description is not None and not isinstance(self.description, str):
            raise ValueError("'description' must be a string.")


@dataclasses.dataclass(kw_only=True)
class PolymerSequence(BaseSequence):
    ctype: ClassVar[C.ChainType]
    kind: ClassVar[str]
    sequence: str
    modifications: list[Modification] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_polymer(self.sequence, self.modifications, self.ctype)

    def __len__(self) -> int:
        return len(self.sequence)

    @property
    def ccd_sequence(self) -> list[str]:
        return _ccd_sequence(self.sequence, self.modifications, self.ctype)


@dataclasses.dataclass(kw_only=True)
class ProteinSequence(PolymerSequence):
    ctype: ClassVar[C.ChainType] = C.ChainType.PROTEIN
    kind: ClassVar[str] = "protein"
    is_multimer: ClassVar[bool] = False
    apo: list[Path] | None = None
    prior: list[Path] | None = None
    templates: list[Template] | None = None
    msa: Path | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_structures(self.apo, self.prior)
        _validate_template_inputs(
            self.apo, (self.templates, self.msa, len(self.sequence), "")
        )


@dataclasses.dataclass(kw_only=True)
class DNASequence(PolymerSequence):
    ctype: ClassVar[C.ChainType] = C.ChainType.DNA
    kind: ClassVar[str] = "dna"


@dataclasses.dataclass(kw_only=True)
class RNASequence(PolymerSequence):
    ctype: ClassVar[C.ChainType] = C.ChainType.RNA
    kind: ClassVar[str] = "rna"


@dataclasses.dataclass(kw_only=True)
class LigandSequence(BaseSequence):
    ctype: ClassVar[C.ChainType] = C.ChainType.LIGAND
    kind: ClassVar[str] = "ligand"
    smiles: str | None = None
    ccd: list[str] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if (self.smiles is None) == (self.ccd is None):
            raise ValueError("Ligand must specify exactly one of 'smiles' or 'ccd'.")
        if self.smiles is not None:
            if not isinstance(self.smiles, str) or not self.smiles.strip():
                raise ValueError("Ligand 'smiles' must be a non-empty string.")
            if Chem.MolFromSmiles(self.smiles) is None:
                raise ValueError("Invalid ligand SMILES.")
        else:
            if not isinstance(self.ccd, list) or not self.ccd:
                raise ValueError("Ligand 'ccd' must be a non-empty list of CCD codes.")
            for code in self.ccd:
                _validate_ccd(code)

    def __len__(self) -> int:
        return 1 if self.smiles is not None else len(self.ccd)


@dataclasses.dataclass(kw_only=True)
class ProteinPair:
    """Two protein components sharing an apo frame; each ID pair is one copy."""

    kind: ClassVar[str] = "protein_pair"
    ctype: ClassVar[C.ChainType] = C.ChainType.PROTEIN
    is_multimer: ClassVar[bool] = True
    id1: list[str]
    id2: list[str]
    sequence1: str
    sequence2: str
    modifications1: list[Modification] = dataclasses.field(default_factory=list)
    modifications2: list[Modification] = dataclasses.field(default_factory=list)
    apo: list[Path] | None = None
    prior: list[Path] | None = None
    templates1: list[Template] | None = None
    templates2: list[Template] | None = None
    msa1: Path | None = None
    msa2: Path | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        for field in ("id1", "id2"):
            ids = getattr(self, field)
            if not isinstance(ids, list) or not ids:
                raise ValueError(f"'{field}' must be a non-empty list of chain IDs.")
        if len(self.id1) != len(self.id2):
            raise ValueError(
                "Protein pair 'id1' and 'id2' must contain the same number of chain IDs."
            )
        _validate_ids(self.id1 + self.id2)
        _validate_polymer(self.sequence1, self.modifications1, self.ctype)
        _validate_polymer(self.sequence2, self.modifications2, self.ctype)
        _validate_structures(self.apo, self.prior)
        _validate_template_inputs(
            self.apo,
            (self.templates1, self.msa1, len(self.sequence1), "1"),
            (self.templates2, self.msa2, len(self.sequence2), "2"),
        )
        if self.description is not None and not isinstance(self.description, str):
            raise ValueError("'description' must be a string.")

    def __len__(self) -> int:
        return len(self.sequence1) + len(self.sequence2)

    @property
    def ccd_sequence1(self) -> list[str]:
        return _ccd_sequence(self.sequence1, self.modifications1, self.ctype)

    @property
    def ccd_sequence2(self) -> list[str]:
        return _ccd_sequence(self.sequence2, self.modifications2, self.ctype)


Sequence = ProteinSequence | DNASequence | RNASequence | LigandSequence | ProteinPair


def _is_single_line_path(path: object) -> bool:
    return (
        isinstance(path, str)
        and bool(path.strip())
        and "\n" not in path
        and "\r" not in path
    )


def _parse_sequence(entry: dict, base_dir: Path) -> Sequence:
    # Select the sequence type and validate its allowed fields.
    if not isinstance(entry, dict) or len(entry) != 1:
        raise ValueError("Each sequence entry must contain exactly one sequence type.")
    kind, data = next(iter(entry.items()))
    common = {"description"}
    match kind:
        case "protein" | "dna" | "rna":
            cls = {"protein": ProteinSequence, "dna": DNASequence, "rna": RNASequence}[
                kind
            ]
            optional = common | {"modifications"}
            if kind == "protein":
                optional |= {"apo", "prior", "templates", "msa"}
            _check_fields(data, {"id", "sequence"}, optional)
        case "protein_pair":
            cls = ProteinPair
            _check_fields(
                data,
                {"id1", "id2", "sequence1", "sequence2"},
                common
                | {
                    "modifications1",
                    "modifications2",
                    "apo",
                    "prior",
                    "templates1",
                    "templates2",
                    "msa1",
                    "msa2",
                },
            )
        case "ligand":
            cls = LigandSequence
            _check_fields(data, {"id"}, common | {"smiles", "ccd"})
        case _:
            raise ValueError(f"Unsupported sequence type: {kind!r}.")
    # Normalize chain IDs and ligand CCD codes into their internal list forms.
    fields = dict(data)
    if kind == "ligand" and isinstance(fields.get("ccd"), str):
        fields["ccd"] = [fields["ccd"]]
    for field in ("id1", "id2") if kind == "protein_pair" else ("id",):
        if isinstance(fields[field], str):
            fields[field] = [fields[field]]
    # Parse residue modifications into validated objects.
    for field in ("modifications", "modifications1", "modifications2"):
        if field not in fields:
            continue
        if not isinstance(fields[field], list):
            raise ValueError(f"'{field}' must be a list of index/ccd mappings.")
        modifications = []
        for modification in fields[field]:
            _check_fields(modification, {"index", "ccd"}, set())
            modifications.append(Modification(**modification))
        fields[field] = modifications
    # Resolve provided structure paths relative to the query file.
    for field in ("apo", "prior"):
        if field not in fields:
            continue
        paths = fields[field]
        if (
            not isinstance(paths, list)
            or not paths
            or any(not _is_single_line_path(path) for path in paths)
        ):
            raise ValueError(f"'{field}' must be a non-empty list of path strings.")
        fields[field] = [(base_dir / path).resolve() for path in paths]
    # Resolve provided A3M MSA file paths relative to the query file.
    for field in ("msa", "msa1", "msa2"):
        if field not in fields:
            continue
        path = fields[field]
        if not _is_single_line_path(path):
            raise ValueError(f"'{field}' must be an A3M file path string.")
        fields[field] = (base_dir / path).resolve()
    # Parse explicit structural templates and resolve their mmCIF paths.
    for field in ("templates", "templates1", "templates2"):
        if field not in fields:
            continue
        raw_templates = fields[field]
        if not isinstance(raw_templates, list):
            raise ValueError(f"'{field}' must be a list of template mappings.")
        parsed_templates = []
        for item in raw_templates:
            _check_fields(
                item,
                {"path"},
                {"chain_id", "query_indices", "template_indices"},
            )
            if not _is_single_line_path(item["path"]):
                raise ValueError(f"'{field}' template 'path' must be a file path string.")
            template_fields = dict(item)
            template_fields["path"] = (base_dir / item["path"]).resolve()
            parsed_templates.append(Template(**template_fields))
        fields[field] = parsed_templates
    return cls(**fields)


@dataclasses.dataclass(kw_only=True)
class Bond:
    atom1: tuple[str, int, str]  # chain ID, 1-based residue index, atom name
    atom2: tuple[str, int, str]

    def __post_init__(self) -> None:
        for atom in (self.atom1, self.atom2):
            if not isinstance(atom, tuple) or len(atom) != 3:
                raise ValueError(
                    "Bond atoms must be (chain_id, residue_index, atom_name) tuples."
                )
            chain_id, residue_index, atom_name = atom
            _validate_ids([chain_id])
            if type(residue_index) is not int or residue_index < 1:
                raise ValueError(
                    "Bond residue index must be a positive, 1-based integer."
                )
            if (
                not isinstance(atom_name, str)
                or not atom_name
                or any(char.isspace() for char in atom_name)
            ):
                raise ValueError(
                    "Bond atom name must be a non-empty string without whitespace."
                )
        if self.atom1 == self.atom2:
            raise ValueError("A bond must connect two different atoms.")


TokenSelector = tuple[str, int | str]


def _validate_selector(selector: TokenSelector) -> None:
    if not isinstance(selector, tuple) or len(selector) != 2:
        raise ValueError(
            "A constraint token must be [chain_id, residue_index or atom_name]."
        )
    chain, position = selector
    _validate_ids([chain])
    if type(position) is int and position > 0:
        return
    if isinstance(position, str) and position and not any(c.isspace() for c in position):
        return
    raise ValueError("Use a positive 1-based residue index or a ligand atom name.")


def _validate_distance(distance: float) -> None:
    if type(distance) not in (int, float) or not 4.0 <= distance <= 20.0:
        raise ValueError("Constraint max_distance must be a number between 4 and 20 Å.")


@dataclasses.dataclass(frozen=True, kw_only=True)
class PocketConstraint:
    binder: str
    sites: tuple[TokenSelector, ...]
    max_distance: float = 6.0

    def __post_init__(self) -> None:
        _validate_ids([self.binder])
        _validate_distance(self.max_distance)
        if not isinstance(self.sites, tuple) or not self.sites:
            raise ValueError("A pocket requires at least one site.")
        for site in self.sites:
            _validate_selector(site)
            if site[0] == self.binder:
                raise ValueError(
                    "A pocket site must be on a chain other than its binder."
                )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ContactConstraint:
    token1: TokenSelector
    token2: TokenSelector
    max_distance: float = 5.0

    def __post_init__(self) -> None:
        _validate_selector(self.token1)
        _validate_selector(self.token2)
        _validate_distance(self.max_distance)
        if self.token1 == self.token2:
            raise ValueError("A Contact must connect two different tokens.")


Constraint = PocketConstraint | ContactConstraint


def parse_constraints(data: object) -> list[Constraint]:
    """Parse serialized query restraints into a canonical representation."""
    if not isinstance(data, list):
        raise ValueError("'constraints' must be a list.")

    def selector(value) -> TokenSelector:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(
                "A constraint token must be [chain_id, residue_index or atom_name]."
            )
        return tuple(value)

    constraints = []
    for index, entry in enumerate(data):
        try:
            _check_fields(entry, set(), {"pocket", "contacts"})
            if len(entry) != 1:
                raise ValueError("Each constraint must contain 'pocket' or 'contacts'.")
            kind, fields = next(iter(entry.items()))
            if kind == "pocket":
                _check_fields(fields, {"binder", "sites"}, {"max_distance", "force"})
                sites = fields["sites"]
                if not isinstance(sites, list):
                    raise ValueError("'pocket.sites' must be a list of tokens.")
                values = {**fields, "sites": tuple(selector(site) for site in sites)}
                if values.pop("force", True) is not True:
                    raise ValueError(
                        "Use force: true or omit force to apply a constraint."
                    )
                constraints.append(PocketConstraint(**values))
            else:
                if not isinstance(fields, list):
                    raise ValueError("'contacts' must be a list of site pairs.")
                for pair_index, pair in enumerate(fields):
                    if not isinstance(pair, list) or len(pair) not in (2, 3):
                        raise ValueError(
                            f"contacts[{pair_index}] requires two sites "
                            "and an optional distance."
                        )
                    left, right, *distance = pair
                    values = {"token1": selector(left), "token2": selector(right)}
                    if distance:
                        values["max_distance"] = distance[0]
                    constraints.append(ContactConstraint(**values))
        except ValueError as error:
            raise ValueError(f"constraints[{index}]: {error}") from error
    return constraints


@dataclasses.dataclass(kw_only=True)
class Query:
    name: str
    sequences: list[Sequence]
    bonds: list[Bond] = dataclasses.field(default_factory=list)
    constraints: list[Constraint] = dataclasses.field(default_factory=list)

    def validate_ccd_codes(self, valid_codes: Set[str]) -> None:
        """Check that explicit ligand and modification codes exist in the CCD.

        Parameters
        ----------
        valid_codes : Set[str]
            Component codes available in the chemical component dictionary.

        Raises
        ------
        ValueError
            An explicit component code is absent from the CCD.
        """
        ccd_codes = set()
        for entry in self.sequences:
            if isinstance(entry, PolymerSequence):
                ccd_codes.update(modification.ccd for modification in entry.modifications)
            elif isinstance(entry, LigandSequence) and entry.ccd is not None:
                ccd_codes.update(entry.ccd)
            elif isinstance(entry, ProteinPair):
                ccd_codes.update(
                    modification.ccd for modification in entry.modifications1
                )
                ccd_codes.update(
                    modification.ccd for modification in entry.modifications2
                )
        if not ccd_codes.issubset(valid_codes):
            missing = ccd_codes - valid_codes
            raise ValueError(
                f"Query {self.name}: {', '.join(sorted(missing))} are missing from CCD."
            )

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.name
        ):
            raise ValueError(
                "Query name must start with a letter or digit and contain only "
                "letters, digits, underscores, dots, and hyphens."
            )
        if not isinstance(self.sequences, list) or not self.sequences:
            raise ValueError("'sequences' must be a non-empty list.")
        # Validate sequence entries and collect unique chain IDs and lengths.
        chain_lengths = {}
        ligand_chains = set()
        for entry in self.sequences:
            if not isinstance(entry, Sequence):
                raise ValueError(f"Unsupported sequence object: {type(entry).__name__}.")
            if isinstance(entry, ProteinPair):
                chains = [
                    (chain_id, length)
                    for pair in zip(entry.id1, entry.id2, strict=True)
                    for chain_id, length in zip(
                        pair, (len(entry.sequence1), len(entry.sequence2)), strict=True
                    )
                ]
            else:
                chains = [(chain_id, len(entry)) for chain_id in entry.id]
            if isinstance(entry, LigandSequence):
                ligand_chains.update(entry.id)
            for chain_id, length in chains:
                if chain_id in chain_lengths:
                    raise ValueError(f"Duplicate chain ID: {chain_id!r}.")
                chain_lengths[chain_id] = length
        # Validate bond references against the collected chains and residue ranges.
        if not isinstance(self.bonds, list):
            raise ValueError("'bonds' must be a list of Bond objects.")
        seen_bonds = set()
        for bond in self.bonds:
            if not isinstance(bond, Bond):
                raise ValueError("'bonds' must contain Bond objects.")
            for chain_id, residue_index, _ in (bond.atom1, bond.atom2):
                if chain_id not in chain_lengths:
                    raise ValueError(f"Bond references unknown chain ID: {chain_id!r}.")
                if residue_index > chain_lengths[chain_id]:
                    raise ValueError(
                        f"Bond residue index {residue_index} exceeds chain "
                        f"{chain_id!r} length {chain_lengths[chain_id]}."
                    )
            key = frozenset((bond.atom1, bond.atom2))
            if key in seen_bonds:
                raise ValueError(f"Duplicate bond: {bond}.")
            seen_bonds.add(key)

        if not isinstance(self.constraints, list):
            raise ValueError("'constraints' must be a list.")
        for constraint in self.constraints:
            if isinstance(constraint, PocketConstraint):
                if constraint.binder not in chain_lengths:
                    raise ValueError(f"Unknown Pocket binder {constraint.binder!r}.")
                selectors = constraint.sites
            elif isinstance(constraint, ContactConstraint):
                selectors = (constraint.token1, constraint.token2)
            else:
                raise ValueError("Expected a PocketConstraint or ContactConstraint.")
            for chain, position in selectors:
                if chain not in chain_lengths:
                    raise ValueError(f"Constraint references unknown chain ID {chain!r}.")
                length = chain_lengths[chain]
                if chain in ligand_chains:
                    if length != 1 or not isinstance(position, str):
                        raise ValueError(
                            f"Use an atom name on a single-component ligand: {chain!r}."
                        )
                elif type(position) is not int or position > length:
                    raise ValueError(
                        f"Expected a 1-based residue index in 1–{length} for {chain!r}."
                    )

    @property
    def supports_affinity(self) -> bool:
        """Whether the query is one protein chain and one noncovalent ligand."""
        proteins = [
            entry for entry in self.sequences if isinstance(entry, ProteinSequence)
        ]
        ligands = [entry for entry in self.sequences if isinstance(entry, LigandSequence)]
        return (
            len(self.sequences) == 2
            and len(proteins) == 1
            and len(ligands) == 1
            and len(proteins[0].id) == 1
            and len(ligands[0].id) == 1
            and len(ligands[0]) == 1
            and not self.bonds
        )

    @property
    def has_protein(self) -> bool:
        """Return whether the query contains any protein entries."""
        return any(
            isinstance(entry, (ProteinSequence, ProteinPair)) for entry in self.sequences
        )

    @property
    def has_protein_pair(self) -> bool:
        """Return whether the query contains any protein pair entries."""
        return any(isinstance(entry, ProteinPair) for entry in self.sequences)

    @property
    def has_ligand(self) -> bool:
        """Return whether the query contains any ligand entries."""
        return any(isinstance(entry, LigandSequence) for entry in self.sequences)

    @property
    def has_dna(self) -> bool:
        """Return whether the query contains any DNA chains."""
        return any(isinstance(entry, DNASequence) for entry in self.sequences)

    @property
    def has_rna(self) -> bool:
        """Return whether the query contains any RNA chains."""
        return any(isinstance(entry, RNASequence) for entry in self.sequences)

    def get_entries(self, *ctype: str | C.ChainType) -> list[Sequence]:
        """Return all entries matching the specified chain types."""
        ctype_set = set()
        for c in ctype:
            if isinstance(c, str):
                c = c.upper()
                if c not in C.ChainType.__members__:
                    raise ValueError(f"Unknown chain type: {c!r}.")
                c = C.ChainType[c]
            ctype_set.add(c)
        return [entry for entry in self.sequences if entry.ctype in ctype_set]

    @property
    def protein_entries(self) -> list[ProteinSequence | ProteinPair]:
        """Protein entries in query order, matching the prepared apo/prior lists."""
        return [
            entry
            for entry in self.sequences
            if isinstance(entry, (ProteinSequence, ProteinPair))
        ]

    @property
    def priority(self) -> tuple[int, str]:
        """Process smaller complexes first, breaking ties by query name."""
        return (
            sum(
                len(entry)
                * len(entry.id1 if isinstance(entry, ProteinPair) else entry.id)
                for entry in self.sequences
            ),
            self.name,
        )

    @classmethod
    def load(cls, path: str | Path) -> "Query":
        path = Path(path)
        with path.open() as handle:
            if path.suffix == ".json":
                data = json.load(handle)
            elif path.suffix in {".yaml", ".yml"}:
                data = yaml.safe_load(handle)
            else:
                raise ValueError(f"Query file must end in .json, .yaml, or .yml: {path}.")
        return cls.from_dict(data, base_dir=path.parent)

    @classmethod
    def from_dict(cls, data: dict, *, base_dir: str | Path) -> "Query":
        """Parse a query dictionary, resolving structure paths relative to base_dir."""
        _check_fields(data, {"name", "sequences"}, {"bonds", "constraints"})
        # Parse sequence entries, retaining their positions in validation errors.
        if not isinstance(data["sequences"], list):
            raise ValueError("'sequences' must be a list.")
        sequences = []
        for index, entry in enumerate(data["sequences"]):
            try:
                sequences.append(_parse_sequence(entry, Path(base_dir)))
            except (ValueError, FileNotFoundError) as error:
                raise type(error)(f"sequences[{index}]: {error}") from error
        # Parse atom-reference pairs before validating the complete query.
        raw_bonds = data.get("bonds", [])
        if not isinstance(raw_bonds, list):
            raise ValueError("'bonds' must be a list of atom-reference pairs.")
        bonds = []
        for atoms in raw_bonds:
            if (
                not isinstance(atoms, list)
                or len(atoms) != 2
                or any(not isinstance(atom, list) for atom in atoms)
            ):
                raise ValueError(
                    "Each bond must contain two "
                    "[chain_id, residue_index, atom_name] lists."
                )
            bonds.append(Bond(atom1=tuple(atoms[0]), atom2=tuple(atoms[1])))
        return cls(
            name=data["name"],
            sequences=sequences,
            bonds=bonds,
            constraints=parse_constraints(data.get("constraints", [])),
        )

    def to_dict(self, *, relative_to: str | Path | None = None) -> dict:
        """Return a query dictionary with absolute paths unless relative_to is set."""
        # Serialize sequence entries and express structure paths for the destination.
        entries = []
        for entry in self.sequences:
            fields = {
                key: value
                for key, value in dataclasses.asdict(entry).items()
                if value is not None
                and not (
                    key in ("modifications", "modifications1", "modifications2")
                    and value == []
                )
            }
            for field in ("apo", "prior"):
                if field in fields:
                    fields[field] = [
                        os.path.relpath(path, relative_to)
                        if relative_to is not None
                        else str(path)
                        for path in fields[field]
                    ]
            for field in ("msa", "msa1", "msa2"):
                if field in fields:
                    path = fields[field]
                    fields[field] = (
                        os.path.relpath(path, relative_to)
                        if relative_to is not None
                        else str(path)
                    )
            for field in ("templates", "templates1", "templates2"):
                if field in fields:
                    serialized_templates = []
                    for item in fields[field]:
                        template_dict = {k: v for k, v in item.items() if v is not None}
                        template_dict["path"] = (
                            os.path.relpath(template_dict["path"], relative_to)
                            if relative_to is not None
                            else str(template_dict["path"])
                        )
                        serialized_templates.append(template_dict)
                    fields[field] = serialized_templates
            entries.append({entry.kind: fields})
        data = {"name": self.name, "sequences": entries}
        if self.bonds:
            data["bonds"] = [[list(bond.atom1), list(bond.atom2)] for bond in self.bonds]
        if self.constraints:
            constraints = []
            for constraint in self.constraints:
                if isinstance(constraint, PocketConstraint):
                    constraints.append(
                        {
                            "pocket": {
                                "binder": constraint.binder,
                                "sites": [list(site) for site in constraint.sites],
                                "max_distance": constraint.max_distance,
                            }
                        }
                    )
                else:
                    if not constraints or "contacts" not in constraints[-1]:
                        constraints.append({"contacts": []})
                    constraints[-1]["contacts"].append(
                        [
                            list(constraint.token1),
                            list(constraint.token2),
                            constraint.max_distance,
                        ]
                    )
            data["constraints"] = constraints
        return data

    def save(self, path: str | Path) -> None:
        path = Path(path)
        data = self.to_dict(relative_to=path.parent)
        if path.suffix == ".json":
            text = json.dumps(data, indent=2) + "\n"
        elif path.suffix in {".yaml", ".yml"}:
            text = yaml.safe_dump(data, sort_keys=False)
        else:
            raise ValueError(f"Query file must end in .json, .yaml, or .yml: {path}.")
        path.write_text(text)

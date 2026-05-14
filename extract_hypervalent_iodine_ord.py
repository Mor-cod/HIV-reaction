"""Extract candidate hypervalent iodine reactions from the Open Reaction Database.

The extractor clones/uses ord-data, scans compressed ORD protobuf datasets, applies
structure-first iodine coordination analysis with RDKit, and writes a CSV plus a
short text summary.
"""

from __future__ import annotations

import gzip
import argparse
import logging
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from tqdm import tqdm

from ord_schema.proto import dataset_pb2


ORD_REPO_URL = "https://github.com/Open-Reaction-Database/ord-data.git"
ORD_DIR = Path("ord-data")
ORD_DATA_DIR = ORD_DIR / "data"
OUTPUT_CSV = Path("hypervalent_iodine_reactions_ord.csv")
SUMMARY_REPORT = Path("summary_report.txt")
LOG_FILE = Path("extraction.log")

NAME_FALLBACK_TERMS = [
    "hypervalent iodine",
    "iodane",
    "iodonium",
    "diaryliodonium",
    "benziodoxole",
    "periodinane",
    "iodine(iii)",
    "iodine(v)",
    "lambda-3 iodine",
    "lambda-5 iodine",
    "lambda3 iodine",
    "lambda5 iodine",
    "ibx",
    "dmp",
    "dess-martin",
    "pida",
    "pifa",
    "koser",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract candidate hypervalent iodine reactions from ORD protobuf files."
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional quick-test limit: scan only the first N ORD .pb.gz files.",
    )
    return parser.parse_args()


@dataclass
class MoleculeRecord:
    smiles: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)


@dataclass
class ReactionComponents:
    reaction_id: str = ""
    reactant_smiles: list[str] = field(default_factory=list)
    reagent_smiles: list[str] = field(default_factory=list)
    product_smiles: list[str] = field(default_factory=list)
    all_molecules: list[MoleculeRecord] = field(default_factory=list)
    full_reaction_smiles: str = ""
    solvent: str = ""
    temperature: str = ""
    time: str = ""
    yield_percent: str = ""
    reaction_notes: str = ""


def setup_logging() -> None:
    logging.basicConfig(
        filename=LOG_FILE,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        filemode="w",
    )
    RDLogger.DisableLog("rdApp.*")


def clone_or_update_ord() -> None:
    """Clone ord-data if absent; otherwise use the local checkout unchanged."""
    if ORD_DIR.exists():
        logging.info("Using existing ORD checkout at %s", ORD_DIR.resolve())
        return

    logging.info("Cloning %s into %s", ORD_REPO_URL, ORD_DIR)
    subprocess.run(
        ["git", "clone", ORD_REPO_URL, str(ORD_DIR)],
        check=True,
    )


def iter_ord_files() -> list[Path]:
    """Return all ORD protobuf gzip files below ord-data/data."""
    if not ORD_DATA_DIR.exists():
        logging.warning("ORD data directory does not exist: %s", ORD_DATA_DIR)
        return []
    return sorted(ORD_DATA_DIR.rglob("*.pb.gz"))


def parse_ord_file(path: Path) -> list:
    """Parse a compressed ORD Dataset protobuf and return its reactions."""
    dataset = dataset_pb2.Dataset()
    try:
        with gzip.open(path, "rb") as handle:
            dataset.ParseFromString(handle.read())
        return list(dataset.reactions)
    except Exception:
        logging.exception("Failed to parse ORD file: %s", path)
        return []


def _safe_str(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"none", "nan"} else text


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        value = _safe_str(value)
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _field_names(message) -> list[str]:
    try:
        return [field.name for field, _ in message.ListFields()]
    except Exception:
        return []


def _get_repeated(message, field_name: str) -> list:
    if not hasattr(message, field_name):
        return []
    try:
        return list(getattr(message, field_name))
    except TypeError:
        return []


def _enum_name(enum_value) -> str:
    try:
        return enum_value.DESCRIPTOR.values_by_number[int(enum_value)].name
    except Exception:
        return _safe_str(enum_value)


def _identifier_value(identifier) -> tuple[str, str]:
    value = ""
    kind = ""
    for attr in ("value", "name", "details"):
        if hasattr(identifier, attr):
            value = _safe_str(getattr(identifier, attr))
            if value:
                break
    if hasattr(identifier, "type"):
        kind = _enum_name(getattr(identifier, "type")).lower()
    return kind, value


def extract_smiles_and_names(molecule) -> MoleculeRecord:
    """Extract structure identifiers and names from an ORD Compound-like message."""
    smiles: list[str] = []
    names: list[str] = []

    for attr in ("smiles", "name", "inchi", "value"):
        if hasattr(molecule, attr):
            value = _safe_str(getattr(molecule, attr))
            if value:
                if attr == "smiles":
                    smiles.append(value)
                elif attr == "name":
                    names.append(value)

    for identifier in _get_repeated(molecule, "identifiers"):
        kind, value = _identifier_value(identifier)
        if not value:
            continue
        if "smiles" in kind:
            smiles.append(value)
        elif "name" in kind or "label" in kind or "cas" in kind:
            names.append(value)
        elif _looks_like_smiles(value):
            smiles.append(value)
        else:
            names.append(value)

    for compound in _get_repeated(molecule, "components"):
        nested = extract_smiles_and_names(compound)
        smiles.extend(nested.smiles)
        names.extend(nested.names)

    for attr in ("compound", "material", "substance", "solution", "solute", "solvent"):
        if hasattr(molecule, attr):
            nested_message = getattr(molecule, attr)
            if nested_message is not None:
                nested = extract_smiles_and_names(nested_message)
                smiles.extend(nested.smiles)
                names.extend(nested.names)

    return MoleculeRecord(smiles=_dedupe(smiles), names=_dedupe(names))


def _looks_like_smiles(value: str) -> bool:
    if not value or " " in value:
        return False
    if not re.search(r"[BCNOFPSIclbrnops#=\[\]\(\)@+\-]", value):
        return False
    return Chem.MolFromSmiles(value) is not None


def _extract_inputs_by_role(reaction) -> tuple[list[MoleculeRecord], list[MoleculeRecord]]:
    reactants: list[MoleculeRecord] = []
    reagents: list[MoleculeRecord] = []

    for reaction_input in getattr(reaction, "inputs", {}).values():
        input_text = _safe_str(getattr(reaction_input, "name", "")).lower()
        for component in _get_repeated(reaction_input, "components"):
            component_role = _enum_name(getattr(component, "reaction_role", "")).lower()
            role_text = " ".join([component_role, input_text])
            target = (
                reagents
                if any(x in role_text for x in ("reagent", "catalyst", "solvent", "workup"))
                else reactants
            )
            target.append(extract_smiles_and_names(component))

    return reactants, reagents


def _extract_outcome_products(reaction) -> list[MoleculeRecord]:
    products: list[MoleculeRecord] = []
    for outcome in _get_repeated(reaction, "outcomes"):
        for product in _get_repeated(outcome, "products"):
            products.append(extract_smiles_and_names(product))
    return products


def _extract_workup_molecules(reaction) -> list[MoleculeRecord]:
    molecules: list[MoleculeRecord] = []
    if hasattr(reaction, "setup"):
        molecules.append(extract_smiles_and_names(getattr(reaction, "setup")))
    for workup in _get_repeated(reaction, "workups"):
        molecules.append(extract_smiles_and_names(workup))
    for observation in _get_repeated(reaction, "observations"):
        molecules.append(extract_smiles_and_names(observation))
    if hasattr(reaction, "conditions"):
        molecules.append(extract_smiles_and_names(getattr(reaction, "conditions")))
    return molecules


def _extract_reaction_identifiers(reaction) -> tuple[str, list[MoleculeRecord]]:
    reaction_smiles = ""
    molecule_records: list[MoleculeRecord] = []
    for identifier in _get_repeated(reaction, "identifiers"):
        kind, value = _identifier_value(identifier)
        if not value:
            continue
        if "reaction_smiles" in kind or ("smiles" in kind and "reaction" in kind):
            reaction_smiles = reaction_smiles or value
        elif "smiles" in kind:
            molecule_records.append(MoleculeRecord(smiles=[value]))
        else:
            molecule_records.append(MoleculeRecord(names=[value]))
    return reaction_smiles, molecule_records


def _extract_notes(reaction) -> str:
    notes: list[str] = []
    for attr in ("notes", "description", "provenance"):
        if hasattr(reaction, attr):
            value = _safe_str(getattr(reaction, attr))
            if value:
                notes.append(value)
    for observation in _get_repeated(reaction, "observations"):
        for field in _field_names(observation):
            value = _safe_str(getattr(observation, field, ""))
            if value:
                notes.append(value)
    return " | ".join(_dedupe(notes))[:3000]


def _extract_conditions(reaction) -> tuple[str, str, str]:
    solvent_names: list[str] = []
    temperatures: list[str] = []
    times: list[str] = []

    condition_messages = _get_repeated(reaction, "conditions")
    if hasattr(reaction, "conditions"):
        condition_messages.append(getattr(reaction, "conditions"))

    for condition in condition_messages:
        solvent_names.extend(extract_smiles_and_names(condition).names)
        text = _safe_str(condition)
        if "temperature" in text.lower():
            temperatures.append(text)
        if "time" in text.lower() or "duration" in text.lower():
            times.append(text)

    for reaction_input in getattr(reaction, "inputs", {}).values():
        name = _safe_str(getattr(reaction_input, "name", ""))
        if "solvent" in name.lower():
            for component in _get_repeated(reaction_input, "components"):
                solvent_names.extend(extract_smiles_and_names(component).names)

    return (
        " | ".join(_dedupe(solvent_names))[:1000],
        " | ".join(_dedupe(temperatures))[:1000],
        " | ".join(_dedupe(times))[:1000],
    )


def extract_yield(reaction) -> str:
    yields: list[str] = []
    for outcome in _get_repeated(reaction, "outcomes"):
        for product in _get_repeated(outcome, "products"):
            measurements = _get_repeated(product, "measurements")
            for measurement in measurements:
                text = _safe_str(measurement)
                if "yield" in text.lower():
                    yields.append(text)
            if hasattr(product, "percentage"):
                yields.append(_safe_str(getattr(product, "percentage")))
    return " | ".join(_dedupe(yields))[:1000]


def extract_reaction_components(reaction) -> ReactionComponents:
    reaction_id = _safe_str(getattr(reaction, "reaction_id", ""))
    reactants, reagents = _extract_inputs_by_role(reaction)
    products = _extract_outcome_products(reaction)
    reaction_smiles, identifier_records = _extract_reaction_identifiers(reaction)
    workup_records = _extract_workup_molecules(reaction)
    solvent, temperature, time = _extract_conditions(reaction)

    all_records = reactants + reagents + products + identifier_records + workup_records

    return ReactionComponents(
        reaction_id=reaction_id,
        reactant_smiles=_dedupe(s for record in reactants for s in record.smiles),
        reagent_smiles=_dedupe(s for record in reagents for s in record.smiles),
        product_smiles=_dedupe(s for record in products for s in record.smiles),
        all_molecules=all_records,
        full_reaction_smiles=reaction_smiles,
        solvent=solvent,
        temperature=temperature,
        time=time,
        yield_percent=extract_yield(reaction),
        reaction_notes=_extract_notes(reaction),
    )


def _format_bond_order(bond) -> str:
    bond_type = str(bond.GetBondType())
    order = bond.GetBondTypeAsDouble()
    return f"{bond_type}:{order:g}"


def analyse_iodine_environment(mol: Chem.Mol, smiles: str) -> list[dict]:
    """Return coordination descriptors for every iodine atom in a molecule."""
    Chem.SanitizeMol(mol, catchErrors=True)
    environments: list[dict] = []
    molecule_has_carbon = any(atom.GetSymbol() == "C" for atom in mol.GetAtoms())
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "I":
            continue
        neighbors = list(atom.GetNeighbors())
        bonds = [mol.GetBondBetweenAtoms(atom.GetIdx(), nbr.GetIdx()) for nbr in neighbors]
        neighbor_symbols = [nbr.GetSymbol() for nbr in neighbors]
        bond_orders = [_format_bond_order(bond) for bond in bonds if bond is not None]
        hetero_count = sum(1 for nbr in neighbors if nbr.GetSymbol() not in {"C", "H"})
        carbon_count = sum(1 for nbr in neighbors if nbr.GetSymbol() == "C")
        attached_to_aromatic_carbon = any(nbr.GetSymbol() == "C" and nbr.GetIsAromatic() for nbr in neighbors)
        attached_to_organic_carbon = carbon_count > 0
        environment = "I(" + ",".join(
            f"{nbr.GetSymbol()}{'*' if nbr.GetIsAromatic() else ''}-{_format_bond_order(bond)}"
            for nbr, bond in zip(neighbors, bonds)
            if bond is not None
        ) + ")"

        environments.append(
            {
                "smiles": smiles,
                "atom_degree": atom.GetDegree(),
                "total_valence": atom.GetTotalValence(),
                "explicit_valence": atom.GetExplicitValence(),
                "formal_charge": atom.GetFormalCharge(),
                "neighbor_atoms": ",".join(neighbor_symbols),
                "bond_orders": ",".join(bond_orders),
                "attached_to_aromatic_carbon": attached_to_aromatic_carbon,
                "attached_to_organic_carbon": attached_to_organic_carbon,
                "heteroatom_neighbors": hetero_count,
                "carbon_neighbors": carbon_count,
                "coordination_environment": environment,
                "covalent_neighbors": len(neighbors),
                "molecule_has_carbon": molecule_has_carbon,
                "iodine_in_ring": atom.IsInRing(),
            }
        )
    return environments


def _is_isolated_iodide(env: dict) -> bool:
    return env["atom_degree"] == 0 and env["formal_charge"] < 0


def _is_simple_organic_iodide_environment(env: dict) -> bool:
    return (
        env["atom_degree"] == 1
        and env["total_valence"] <= 1
        and env["explicit_valence"] <= 1
        and env["formal_charge"] == 0
        and env["covalent_neighbors"] == 1
        and env["carbon_neighbors"] == 1
        and env["heteroatom_neighbors"] == 0
    )


def classify_iodine_environment(env: dict) -> str:
    """Classify an iodine atom environment for extraction filtering.

    The extractor keeps organic hypervalent iodine motifs and a small uncertain
    bucket, while dropping iodide salts, simple C-I compounds, and fully
    inorganic iodates/periodates.
    """
    if _is_isolated_iodide(env):
        return "simple_iodide"

    if _is_simple_organic_iodide_environment(env):
        return "simple_iodide"

    if not env["molecule_has_carbon"] or not env["attached_to_organic_carbon"]:
        return "inorganic_iodine"

    organic_hypervalent = (
        env["formal_charge"] > 0
        or env["covalent_neighbors"] >= 2
        or env["total_valence"] > 1
        or env["explicit_valence"] > 1
        or env["heteroatom_neighbors"] >= 1
        or (env["attached_to_aromatic_carbon"] and env["covalent_neighbors"] >= 2)
        or (env["iodine_in_ring"] and env["heteroatom_neighbors"] >= 1)
    )
    if organic_hypervalent:
        return "organic_hypervalent"

    return "uncertain"


def _retain_iodine_classification(classification: str) -> bool:
    return classification in {"organic_hypervalent", "uncertain"}


def mol_has_hypervalent_iodine(smiles: str) -> tuple[bool, list[dict], bool]:
    """Return (has_retained_candidate, matching_envs, contains_any_iodine)."""
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        logging.exception("RDKit failed to parse SMILES: %s", smiles)
        return False, [], False
    if mol is None:
        return False, [], False

    iodine_envs = analyse_iodine_environment(mol, smiles)
    if not iodine_envs:
        return False, [], False

    matches = []
    for env in iodine_envs:
        classification = classify_iodine_environment(env)
        env["iodine_classification"] = classification
        if _retain_iodine_classification(classification):
            matches.append(env)

    return bool(matches), matches, True


def detect_iodine_from_name(names: Iterable[str]) -> list[str]:
    matches: list[str] = []
    for name in names:
        lowered = name.lower()
        if any(term in lowered for term in NAME_FALLBACK_TERMS):
            matches.append(name)
    return _dedupe(matches)


def build_reaction_smiles(components: ReactionComponents) -> str:
    if components.full_reaction_smiles:
        return components.full_reaction_smiles
    return ">".join(
        [
            ".".join(components.reactant_smiles),
            ".".join(components.reagent_smiles),
            ".".join(components.product_smiles),
        ]
    )


def _scan_reaction_for_iodine(components: ReactionComponents) -> tuple[bool, list[dict], list[str], bool]:
    contains_any_iodine = False
    structure_matches: list[dict] = []
    matched_names: list[str] = []
    had_any_structure = False

    for record in components.all_molecules:
        matched_names.extend(record.names)
        for smiles in record.smiles:
            had_any_structure = True
            has_hv, envs, has_i = mol_has_hypervalent_iodine(smiles)
            contains_any_iodine = contains_any_iodine or has_i
            if has_hv:
                for env in envs:
                    env["names"] = " | ".join(record.names)
                structure_matches.extend(envs)

    fallback_names: list[str] = []
    if not had_any_structure:
        all_names = [name for record in components.all_molecules for name in record.names]
        fallback_names = detect_iodine_from_name(all_names)

    return contains_any_iodine, structure_matches, fallback_names, had_any_structure


def _row_from_match(dataset_file: Path, components: ReactionComponents, env: dict, method: str, names: str) -> dict:
    return {
        "dataset_file": str(dataset_file),
        "reaction_id": components.reaction_id,
        "reaction_smiles": build_reaction_smiles(components),
        "reactant_smiles": ".".join(components.reactant_smiles),
        "reagent_smiles": ".".join(components.reagent_smiles),
        "product_smiles": ".".join(components.product_smiles),
        "matched_iodine_species_smiles": env.get("smiles", ""),
        "matched_iodine_species_names": names,
        "iodine_detection_method": method,
        "classification": env.get("iodine_classification", ""),
        "iodine_atom_degree": env.get("atom_degree", ""),
        "iodine_total_valence": env.get("total_valence", ""),
        "iodine_explicit_valence": env.get("explicit_valence", ""),
        "iodine_formal_charge": env.get("formal_charge", ""),
        "iodine_neighbor_atoms": env.get("neighbor_atoms", ""),
        "iodine_bond_orders": env.get("bond_orders", ""),
        "iodine_coordination_environment": env.get("coordination_environment", ""),
        "solvent": components.solvent,
        "temperature": components.temperature,
        "time": components.time,
        "yield_percent": components.yield_percent,
        "reaction_notes": components.reaction_notes,
    }


def _write_summary(
    rows: list[dict],
    total_files: int,
    total_reactions: int,
    iodine_reactions: int,
) -> None:
    df = pd.DataFrame(rows)
    hv_reactions = set(zip(df.get("dataset_file", []), df.get("reaction_id", []))) if not df.empty else set()
    structure_rows = df[df["iodine_detection_method"] == "structure"] if not df.empty else pd.DataFrame()
    fallback_rows = df[df["iodine_detection_method"] == "name_fallback"] if not df.empty else pd.DataFrame()
    organic_rows = df[df["classification"] == "organic_hypervalent"] if not df.empty else pd.DataFrame()
    uncertain_rows = df[df["classification"] == "uncertain"] if not df.empty else pd.DataFrame()

    lines = [
        f"total ORD files scanned: {total_files}",
        f"total reactions scanned: {total_reactions}",
        f"number of reactions containing any iodine species: {iodine_reactions}",
        f"number of reactions classified as hypervalent iodine candidates: {len(hv_reactions)}",
        f"number detected by structure: {len(set(zip(structure_rows.get('dataset_file', []), structure_rows.get('reaction_id', []))))}",
        f"number detected only by name fallback: {len(set(zip(fallback_rows.get('dataset_file', []), fallback_rows.get('reaction_id', []))))}",
        f"number classified organic_hypervalent: {len(set(zip(organic_rows.get('dataset_file', []), organic_rows.get('reaction_id', []))))}",
        f"number classified uncertain: {len(set(zip(uncertain_rows.get('dataset_file', []), uncertain_rows.get('reaction_id', []))))}",
        f"number with reaction SMILES: {int(df['reaction_smiles'].astype(bool).sum()) if not df.empty else 0}",
        f"number with yield data: {int(df['yield_percent'].astype(bool).sum()) if not df.empty else 0}",
        "",
        "top 30 iodine coordination environments:",
    ]

    for value, count in Counter(df.get("iodine_coordination_environment", [])).most_common(30):
        lines.append(f"{count}\t{value}")

    lines.append("")
    lines.append("top 30 matched iodine species names:")
    name_counter: Counter[str] = Counter()
    for value in df.get("matched_iodine_species_names", []):
        for name in str(value).split(" | "):
            if name:
                name_counter[name] += 1
    for value, count in name_counter.most_common(30):
        lines.append(f"{count}\t{value}")

    lines.append("")
    lines.append("top 30 source dataset files:")
    for value, count in Counter(df.get("dataset_file", [])).most_common(30):
        lines.append(f"{count}\t{value}")

    SUMMARY_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    setup_logging()
    clone_or_update_ord()

    files = iter_ord_files()
    if args.max_files is not None:
        if args.max_files < 1:
            raise ValueError("--max-files must be a positive integer")
        files = files[: args.max_files]
        logging.info("Quick-test mode enabled: scanning first %s ORD files", args.max_files)

    rows: list[dict] = []
    total_reactions = 0
    iodine_reaction_keys: set[tuple[str, str]] = set()

    for path in tqdm(files, desc="Scanning ORD protobuf files"):
        reactions = parse_ord_file(path)
        for reaction in reactions:
            total_reactions += 1
            try:
                components = extract_reaction_components(reaction)
                reaction_key = (str(path), components.reaction_id or f"row_{total_reactions}")
                if not components.reaction_id:
                    components.reaction_id = reaction_key[1]
                contains_i, structure_matches, fallback_names, _ = _scan_reaction_for_iodine(components)
                if contains_i or fallback_names:
                    iodine_reaction_keys.add(reaction_key)

                if structure_matches:
                    for env in structure_matches:
                        rows.append(
                            _row_from_match(
                                path,
                                components,
                                env,
                                "structure",
                                env.get("names", ""),
                            )
                        )
                elif fallback_names:
                    empty_env = {
                        "smiles": "",
                        "coordination_environment": "name_fallback_no_structure",
                        "iodine_classification": "uncertain",
                    }
                    rows.append(
                        _row_from_match(
                            path,
                            components,
                            empty_env,
                            "name_fallback",
                            " | ".join(fallback_names),
                        )
                    )
            except Exception:
                logging.exception("Failed to extract reaction from %s", path)

    columns = [
        "dataset_file",
        "reaction_id",
        "reaction_smiles",
        "reactant_smiles",
        "reagent_smiles",
        "product_smiles",
        "matched_iodine_species_smiles",
        "matched_iodine_species_names",
        "iodine_detection_method",
        "classification",
        "iodine_atom_degree",
        "iodine_total_valence",
        "iodine_explicit_valence",
        "iodine_formal_charge",
        "iodine_neighbor_atoms",
        "iodine_bond_orders",
        "iodine_coordination_environment",
        "solvent",
        "temperature",
        "time",
        "yield_percent",
        "reaction_notes",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(OUTPUT_CSV, index=False)
    _write_summary(rows, len(files), total_reactions, len(iodine_reaction_keys))

    logging.info("Wrote %s and %s", OUTPUT_CSV, SUMMARY_REPORT)
    print(f"Wrote {OUTPUT_CSV} with {len(rows)} matched rows")
    print(f"Wrote {SUMMARY_REPORT}")
    print(f"See {LOG_FILE} for parse/extraction warnings")


if __name__ == "__main__":
    main()

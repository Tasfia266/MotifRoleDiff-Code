"""Generation metrics: validity, uniqueness, novelty, stability, QED, FCD.

Definitions follow the paper's Experimental Setup and are applied identically to
every condition:

validity
    fraction of samples that decode to an RDKit-sanitizable molecule.
uniqueness
    distinct canonical SMILES as a fraction of the valid samples.
novelty
    fraction of the distinct valid molecules that do not appear in the training set.
atom / molecule stability
    fraction of atoms (resp. molecules) with a valid valence.
QED
    mean quantitative estimate of drug-likeness over the valid molecules.
FCD
    Frechet ChemNet Distance against a **held-out reference split**, never the
    training set. Lower is better.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

from rdkit import Chem, RDLogger

from motifrole_diff.data.chem_utils import build_molecule, check_stability, mol2smiles

RDLogger.DisableLog("rdApp.*")


def canonical_smiles(smiles: Optional[str]) -> Optional[str]:
    """Canonicalize a SMILES string, or return ``None`` if it does not parse."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(mol) if mol is not None else None


def graph_to_smiles(graph, atom_decoder: Sequence[str]) -> Optional[str]:
    """Canonical SMILES for a decoded graph, or ``None`` on any failure.

    Failure is the normal outcome for an invalid sample and is not an error: the
    fraction of ``None`` results is exactly what ``validity`` measures.
    """
    if graph is None:
        return None
    try:
        smiles = mol2smiles(build_molecule(graph, atom_decoder))
        return canonical_smiles(smiles) if smiles else None
    except Exception:
        return None


def decode_rows(rows: Iterable, tokenizer, atom_decoder: Sequence[str]) -> list:
    """Decode token rows to canonical SMILES, keeping ``None`` for failures."""
    smiles = []
    for row in rows:
        try:
            graph = tokenizer.decode(row)
        except Exception:
            graph = None
        smiles.append(graph_to_smiles(graph, atom_decoder))
    return smiles


def mean_qed(smiles: Iterable[Optional[str]]) -> float:
    """Mean QED over the parseable molecules; ``nan`` if there are none."""
    from rdkit.Chem import QED

    values = []
    for smi in smiles:
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            values.append(float(QED.qed(mol)))
        except Exception:
            continue
    return sum(values) / len(values) if values else float("nan")


def evaluate_rows(
    rows: Sequence,
    tokenizer,
    atom_decoder: Sequence[str],
    train_smiles: Optional[set] = None,
    include_qed: bool = True,
) -> dict:
    """Compute the full metric set for a batch of generated token rows.

    Args:
        rows: generated token-id rows.
        tokenizer: the tokenizer that produced them, for decoding.
        atom_decoder: atom-type index -> element symbol.
        train_smiles: canonical training SMILES, for novelty. ``None`` leaves
            novelty as ``nan``.
        include_qed: also compute mean QED.

    Returns:
        A dict of metric name -> value.
    """
    n = len(rows)
    decoded = []
    for row in rows:
        try:
            decoded.append(tokenizer.decode(row))
        except Exception:
            decoded.append(None)

    def has_atoms(g) -> bool:
        return g is not None and getattr(g, "x", None) is not None and g.x.numel() > 0

    decodable = [g for g in decoded if has_atoms(g)]
    smiles = [graph_to_smiles(g, atom_decoder) for g in decoded]
    valid = [s for s in smiles if s is not None]
    unique = set(valid)

    novelty = float("nan")
    if train_smiles is not None and unique:
        novelty = sum(1 for s in unique if s not in train_smiles) / len(unique)

    try:
        stability = check_stability(decodable, atom_decoder) if decodable else {}
    except Exception:
        stability = {}

    result = dict(
        num_samples=n,
        validity=len(valid) / n if n else 0.0,
        uniqueness=len(unique) / len(valid) if valid else 0.0,
        novelty=novelty,
        decodability=len(decodable) / n if n else 0.0,
        atom_stability=stability.get("atm_stable", float("nan")),
        molecule_stability=stability.get("mol_stable", float("nan")),
    )
    if include_qed:
        result["qed"] = mean_qed(valid)
    return result


def frechet_chemnet_distance(
    generated: Sequence[str], reference_stats, fcd_model
) -> float:
    """FCD of ``generated`` against a precomputed reference.

    Args:
        generated: valid canonical SMILES from the model.
        reference_stats: output of ``fcd_model.precalc(reference_smiles)``.
        fcd_model: an ``fcd_torch.FCD`` instance.

    Returns:
        The FCD, or ``nan`` if nothing valid was generated.
    """
    if not generated:
        return float("nan")
    return float(fcd_model(pgen=fcd_model.precalc(list(generated)), pref=reference_stats))

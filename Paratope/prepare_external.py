#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Construct the external paratope evaluation set from the ParaEM manifest.

Antibody instances are mapped to SAbDab2, CDRs are extracted using IMGT
numbering, and residue labels are assigned using a 4.5 Å heavy-atom
antibody-antigen contact criterion.
"""
import argparse
import csv
import gzip
import io
import json
import math
import re
import shlex
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import requests


API = "https://sabdab.opig.stats.ox.ac.uk/api"


AA3 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
}


# IMGT CDR definition:
# CDR1: 27-38
# CDR2: 56-65
# CDR3: 105-117
CDR_RANGES = {
    "1": (27, 38),
    "2": (56, 65),
    "3": (105, 117),
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--external_csv",
        required=True,
    )

    parser.add_argument(
        "--out_dir",
        required=True,
    )

    parser.add_argument(
        "--contact_cutoff",
        type=float,
        default=4.5,
    )

    parser.add_argument(
        "--max_rows",
        type=int,
        default=0,
        help="0 means process all rows.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
    )

    parser.add_argument(
        "--sleep",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--allow_partial",
        action="store_true",
        help=(
            "Diagnostic only. "
            "Default behavior requires all six "
            "H1/H2/H3/L1/L2/L3 CDRs."
        ),
    )

    return parser.parse_args()


# ============================================================
# ID utilities
# ============================================================

def ext_pdb_id(x):
    """
    Convert:
        10EN -> pdb_000010en
        9HVW -> pdb_00009hvw

    Already-extended IDs are preserved.
    """

    s = str(x).strip().lower()

    if s.startswith("pdb_"):
        return s

    return "pdb_" + s.rjust(8, "0")


def split_ids(x):
    if x is None:
        return []

    if isinstance(x, float) and pd.isna(x):
        return []

    return [
        z.strip()
        for z in re.split(
            r"[;|,\s]+",
            str(x),
        )
        if z.strip()
    ]


# ============================================================
# HTTP
# ============================================================

def get_json(
    session,
    path,
    timeout,
):
    url = API + path

    last_error = None

    for attempt in range(5):

        try:

            response = session.get(
                url,
                timeout=timeout,
                headers={
                    "Accept":
                        "application/json",

                    "User-Agent":
                        "UnifyLLM-ParaEM-External/1.0",
                },
            )

            content_type = (
                response.headers.get(
                    "Content-Type",
                    "",
                )
                .lower()
            )

            if "json" not in content_type:

                raise RuntimeError(
                    f"{url}: expected JSON, "
                    f"got status={response.status_code}, "
                    f"content-type={content_type}"
                )

            response.raise_for_status()

            return response.json()

        except Exception as exc:

            last_error = exc

            if attempt < 4:

                time.sleep(
                    1.5
                    * (attempt + 1)
                )

    raise RuntimeError(
        f"GET failed: {url}; "
        f"last={last_error}"
    )


def post_tar(
    session,
    path,
    body,
    timeout,
):
    url = API + path

    last_error = None

    for attempt in range(5):

        try:

            response = session.post(
                url,
                json=body,
                timeout=timeout,
                headers={
                    "User-Agent":
                        "UnifyLLM-ParaEM-External/1.0",
                },
            )

            response.raise_for_status()

            data = response.content

            # Validate returned archive.
            with tarfile.open(
                fileobj=io.BytesIO(data),
                mode="r:*",
            ) as tf:

                names = tf.getnames()

                if not names:
                    raise RuntimeError(
                        "empty tar archive"
                    )

            return data

        except Exception as exc:

            last_error = exc

            if attempt < 4:

                time.sleep(
                    1.5
                    * (attempt + 1)
                )

    raise RuntimeError(
        f"POST failed: {url}; "
        f"last={last_error}"
    )


# ============================================================
# PDB-chain -> SAbDab2 logical-chain mapping
# ============================================================

def chain_inventory(entry):
    """
    SAbDab2 /pdb/{id} exposes polymer_instances.

    Important fields:
        pdb_auth_asym_id
        sabdab_auth_asym_id
        sabdab_chain_type

    This bridges the OLD ParaEM chain ID to
    the current SAbDab2 logical chain.
    """

    result = []

    for polymer in (
        entry.get(
            "polymer_instances"
        )
        or []
    ):

        if not isinstance(
            polymer,
            dict,
        ):
            continue

        result.append(
            {
                "pdb_chain":
                    str(
                        polymer.get(
                            "pdb_auth_asym_id"
                        )
                        or ""
                    ),

                "sabdab_chain":
                    str(
                        polymer.get(
                            "sabdab_auth_asym_id"
                        )
                        or ""
                    ),

                "chain_type":
                    str(
                        polymer.get(
                            "sabdab_chain_type"
                        )
                        or ""
                    ),
            }
        )

    return result


def map_old_chain(
    inventory,
    old_chain,
    role,
):
    """
    role = H or L

    H accepts SAbDab2 chain type H.
    Light accepts K or L.
    """

    allowed = (
        {"H"}
        if role == "H"
        else {"K", "L"}
    )

    # Preferred mapping:
    # original PDB auth chain -> SAbDab logical chain.
    hits = [
        row["sabdab_chain"]
        for row in inventory
        if (
            row["pdb_chain"]
            == old_chain
            and row["chain_type"]
            in allowed
            and row[
                "sabdab_chain"
            ]
        )
    ]

    hits = list(
        dict.fromkeys(
            hits
        )
    )

    if hits:
        return hits

    # Fallback:
    # logical chain retained same name.
    hits = [
        row["sabdab_chain"]
        for row in inventory
        if (
            row[
                "sabdab_chain"
            ]
            == old_chain
            and row[
                "chain_type"
            ]
            in allowed
        )
    ]

    return list(
        dict.fromkeys(
            hits
        )
    )


# ============================================================
# Antibody instance selection
# ============================================================

def instance_hl(full_instance):
    heavy = (
        full_instance.get(
            "heavy_like_segment"
        )
    )

    light = (
        full_instance.get(
            "light_like_segment"
        )
    )

    heavy_chain = (
        str(
            heavy.get(
                "sabdab_auth_asym_id"
            )
            or ""
        )
        if isinstance(
            heavy,
            dict,
        )
        else ""
    )

    light_chain = (
        str(
            light.get(
                "sabdab_auth_asym_id"
            )
            or ""
        )
        if isinstance(
            light,
            dict,
        )
        else ""
    )

    return (
        heavy_chain,
        light_chain,
    )


def select_instance(
    session,
    entry,
    heavy_candidates,
    light_candidates,
    timeout,
):
    """
    Select exact SAbDab2 antibody instance from
    the mapped logical H/L chains.

    No CDR sequence guessing is performed.
    """

    matches = []

    instances = (
        entry.get(
            "antibody_instances"
        )
        or []
    )

    for item in instances:

        if (
            not isinstance(
                item,
                dict,
            )
            or not item.get("id")
        ):
            continue

        instance_id = item["id"]

        full_instance = get_json(
            session,
            f"/antibody-instance/{instance_id}",
            timeout,
        )

        (
            heavy_chain,
            light_chain,
        ) = instance_hl(
            full_instance
        )

        heavy_ok = (
            not heavy_candidates
            or heavy_chain
            in heavy_candidates
        )

        light_ok = (
            not light_candidates
            or light_chain
            in light_candidates
        )

        if (
            heavy_ok
            and light_ok
        ):

            matches.append(
                (
                    instance_id,
                    heavy_chain,
                    light_chain,
                    full_instance,
                )
            )

    if len(matches) == 1:
        return matches[0]

    if len(matches) == 0:

        raise RuntimeError(
            "no antibody instance matched; "
            f"H candidates={heavy_candidates}, "
            f"L candidates={light_candidates}"
        )

    raise RuntimeError(
        "multiple antibody instances matched: "
        + ", ".join(
            x[0]
            for x in matches
        )
    )


# ============================================================
# Download official SAbDab2 instance structure
# ============================================================

def download_instance_tar(
    session,
    pdb_id,
    heavy_chain,
    light_chain,
    cache_path,
    timeout,
):
    """
    Request the exact antibody instance
    plus its antigen chains.

    SAbDab2 returns an archive containing:
        instance structure(s)
        SAbDab_summary.csv
    """

    if (
        cache_path.exists()
        and cache_path.stat().st_size
        > 1000
    ):
        return (
            cache_path.read_bytes()
        )

    body = {
        "structures": [
            {
                "pdb_id":
                    pdb_id,

                "antibody_instances": [
                    {
                        "heavy_chain":
                            heavy_chain,

                        "light_chain":
                            light_chain,

                        "include_antigen":
                            True,
                    }
                ],
            }
        ]
    }

    data = post_tar(
        session,
        "/download/structures",
        body,
        timeout,
    )

    cache_path.write_bytes(
        data
    )

    return data


# ============================================================
# Archive parsing
# ============================================================

def read_archive(
    data,
    pdb_id,
    heavy_chain,
    light_chain,
):
    """
    Return:
        cif_text
        summary_rows
        selected archive filename
    """

    with tarfile.open(
        fileobj=io.BytesIO(data),
        mode="r:*",
    ) as tf:

        names = tf.getnames()

        summary_files = [
            name
            for name in names
            if name.endswith(
                "SAbDab_summary.csv"
            )
        ]

        if len(
            summary_files
        ) != 1:

            raise RuntimeError(
                "expected exactly one "
                "SAbDab_summary.csv; "
                f"found={summary_files}"
            )

        summary_text = (
            tf.extractfile(
                summary_files[0]
            )
            .read()
            .decode(
                "utf-8-sig"
            )
        )

        summary_rows = list(
            csv.DictReader(
                io.StringIO(
                    summary_text
                )
            )
        )

        prefix = (
            f"{pdb_id}_"
            f"{heavy_chain or '+'}_"
            f"{light_chain or '+'}_"
        )

        candidates = [
            name
            for name in names
            if (
                name.endswith(
                    ".cif.gz"
                )
                and name
                .split("/")[-1]
                .startswith(
                    prefix
                )
            )
        ]

        antigen_candidates = [
            name
            for name in candidates
            if name.endswith(
                "_abag.cif.gz"
            )
        ]

        if (
            len(
                antigen_candidates
            )
            == 1
        ):
            chosen = (
                antigen_candidates[0]
            )

        elif len(
            candidates
        ) == 1:
            chosen = candidates[0]

        else:
            raise RuntimeError(
                "cannot uniquely identify "
                "instance structure; "
                f"prefix={prefix}; "
                f"candidates={candidates}"
            )

        cif_gz = (
            tf.extractfile(
                chosen
            )
            .read()
        )

        cif_text = (
            gzip.decompress(
                cif_gz
            )
            .decode(
                "utf-8"
            )
        )

    return (
        cif_text,
        summary_rows,
        chosen,
    )


def summary_value(
    row,
    *keys,
):
    for key in keys:

        if (
            key in row
            and row[key]
            not in (
                None,
                "",
            )
        ):
            return str(
                row[key]
            )

    return ""


def select_summary_row(
    rows,
    heavy_chain,
    light_chain,
):
    matches = [
        row
        for row in rows
        if (
            summary_value(
                row,
                "Hchain",
            )
            == heavy_chain
            and
            summary_value(
                row,
                "Lchain",
            )
            == light_chain
        )
    ]

    if len(matches) == 1:
        return matches[0]

    if len(rows) == 1:
        return rows[0]

    raise RuntimeError(
        "cannot uniquely select "
        "SAbDab summary row; "
        f"H={heavy_chain}, "
        f"L={light_chain}, "
        f"rows={len(rows)}, "
        f"matches={len(matches)}"
    )


# ============================================================
# Pure-Python mmCIF parsing
# ============================================================

def tokenize(line):
    try:
        return shlex.split(
            line,
            posix=True,
        )

    except Exception:
        return line.split()


def parse_atom_site(
    cif_text,
):
    """
    Dependency-free parser of SAbDab2
    IMGT-numbered mmCIF _atom_site.

    SAbDab2 antibody auth_seq_id has already
    been overwritten with IMGT numbering.
    """

    lines = (
        cif_text.splitlines()
    )

    headers = None
    rows = None

    i = 0

    while i < len(lines):

        if (
            lines[i].strip()
            != "loop_"
        ):
            i += 1
            continue

        i += 1

        current_headers = []

        while (
            i < len(lines)
            and lines[i]
            .strip()
            .startswith("_")
        ):

            current_headers.append(
                lines[i]
                .strip()
                .split()[0]
            )

            i += 1

        if (
            not current_headers
            or not current_headers[
                0
            ].startswith(
                "_atom_site."
            )
        ):
            continue

        width = len(
            current_headers
        )

        buffer = []

        current_rows = []

        while i < len(lines):

            s = (
                lines[i]
                .strip()
            )

            if (
                s == "#"
                or s == "loop_"
                or s.startswith("_")
            ):
                break

            if s:

                buffer.extend(
                    tokenize(
                        lines[i]
                    )
                )

                while (
                    len(buffer)
                    >= width
                ):

                    current_rows.append(
                        buffer[
                            :width
                        ]
                    )

                    buffer = (
                        buffer[
                            width:
                        ]
                    )

            i += 1

        headers = (
            current_headers
        )

        rows = current_rows

        break

    if headers is None:

        raise RuntimeError(
            "no _atom_site loop "
            "found in SAbDab2 mmCIF"
        )

    index = {
        header.split(
            ".",
            1,
        )[1]:
            j
        for j, header
        in enumerate(headers)
    }

    def value(
        row,
        key,
        default="",
    ):
        if key not in index:
            return default

        x = row[
            index[key]
        ]

        if x in (
            ".",
            "?",
        ):
            return ""

        return x

    chains = defaultdict(
        list
    )

    residue_lookup = defaultdict(
        dict
    )

    first_model = None

    for row in rows:

        if value(
            row,
            "group_PDB",
        ) not in (
            "ATOM",
            "HETATM",
        ):
            continue

        model = (
            value(
                row,
                "pdbx_PDB_model_num",
                "1",
            )
            or "1"
        )

        if first_model is None:
            first_model = model

        if model != first_model:
            continue

        alt = value(
            row,
            "label_alt_id",
        )

        if alt not in (
            "",
            "A",
            "1",
        ):
            continue

        chain = value(
            row,
            "auth_asym_id",
        )

        if not chain:
            continue

        try:
            residue_number = int(
                value(
                    row,
                    "auth_seq_id",
                )
            )

        except Exception:
            continue

        insertion = value(
            row,
            "pdbx_PDB_ins_code",
        )

        residue_name = (
            value(
                row,
                "auth_comp_id",
            )
            or
            value(
                row,
                "label_comp_id",
            )
        ).upper()

        key = (
            residue_number,
            insertion,
        )

        if (
            key
            not in
            residue_lookup[
                chain
            ]
        ):

            residue = {
                "num":
                    residue_number,

                "ins":
                    insertion,

                "aa":
                    AA3.get(
                        residue_name,
                        "X",
                    ),

                "resname":
                    residue_name,

                "atoms": [],
            }

            residue_lookup[
                chain
            ][key] = residue

            chains[
                chain
            ].append(
                residue
            )

        try:
            x = float(
                value(
                    row,
                    "Cartn_x",
                )
            )

            y = float(
                value(
                    row,
                    "Cartn_y",
                )
            )

            z = float(
                value(
                    row,
                    "Cartn_z",
                )
            )

        except Exception:
            continue

        element = (
            value(
                row,
                "type_symbol",
            )
            .upper()
        )

        residue_lookup[
            chain
        ][key][
            "atoms"
        ].append(
            (
                x,
                y,
                z,
                element,
            )
        )

    return dict(
        chains
    )


# ============================================================
# Antigen / contact labels
# ============================================================

def split_antigen_chains(x):
    if not x:
        return []

    return [
        z.strip()
        for z in re.split(
            r"[|;,\s]+",
            x,
        )
        if z.strip()
    ]


def antigen_atoms(
    structure,
    antigen_chains,
):
    atoms = []

    missing = []

    for chain in (
        antigen_chains
    ):

        residues = (
            structure.get(
                chain
            )
        )

        if residues is None:

            missing.append(
                chain
            )

            continue

        for residue in residues:

            for (
                x,
                y,
                z,
                element,
            ) in residue[
                "atoms"
            ]:

                if (
                    element
                    != "H"
                ):

                    atoms.append(
                        (
                            x,
                            y,
                            z,
                        )
                    )

    return (
        atoms,
        missing,
    )


def build_grid(
    atoms,
    cutoff,
):
    grid = defaultdict(
        list
    )

    for (
        x,
        y,
        z,
    ) in atoms:

        key = (
            math.floor(
                x / cutoff
            ),

            math.floor(
                y / cutoff
            ),

            math.floor(
                z / cutoff
            ),
        )

        grid[key].append(
            (
                x,
                y,
                z,
            )
        )

    return grid


def is_contact(
    residue,
    grid,
    cutoff,
):
    cutoff2 = (
        cutoff
        * cutoff
    )

    for (
        x,
        y,
        z,
        element,
    ) in residue["atoms"]:

        if element == "H":
            continue

        gx = math.floor(
            x / cutoff
        )

        gy = math.floor(
            y / cutoff
        )

        gz = math.floor(
            z / cutoff
        )

        for dx in (
            -1,
            0,
            1,
        ):

            for dy in (
                -1,
                0,
                1,
            ):

                for dz in (
                    -1,
                    0,
                    1,
                ):

                    nearby = grid.get(
                        (
                            gx + dx,
                            gy + dy,
                            gz + dz,
                        ),
                        (),
                    )

                    for (
                        ax,
                        ay,
                        az,
                    ) in nearby:

                        distance2 = (
                            (x - ax)
                            ** 2
                            +
                            (y - ay)
                            ** 2
                            +
                            (z - az)
                            ** 2
                        )

                        if (
                            distance2
                            <= cutoff2
                        ):
                            return 1

    return 0


# ============================================================
# Direct IMGT CDR extraction
# ============================================================

def make_cdr_records(
    structure,
    chain,
    prefix,
    summary,
    antigen_grid,
    cutoff,
    parent_id,
    instance_id,
):
    """
    The downloaded SAbDab2 structure is ALREADY
    IMGT numbered.

    No sequence matching is performed.

    CDR residue ranges:
        27-38
        56-65
        105-117

    File order is retained for insertion positions.
    """

    residues = (
        structure.get(
            chain
        )
    )

    if residues is None:

        raise RuntimeError(
            f"antibody chain "
            f"{chain} missing "
            "in SAbDab2 crop"
        )

    records = []

    parent_sequence = (
        summary_value(
            summary,
            (
                "VH"
                if prefix == "H"
                else "VL"
            ),
        )
    )

    for (
        cdr_number,
        (
            low,
            high,
        ),
    ) in CDR_RANGES.items():

        cdr_name = (
            f"{prefix}"
            f"{cdr_number}"
        )

        expected_sequence = (
            summary_value(
                summary,
                f"CDR-{cdr_name}",
            )
        )

        if not expected_sequence:

            raise RuntimeError(
                f"{cdr_name}: "
                "missing from "
                "SAbDab2 summary"
            )

        # Preserve structure file order.
        # This is important for IMGT CDR3 insertions.
        cdr_residues = [
            residue
            for residue in residues
            if (
                low
                <= residue[
                    "num"
                ]
                <= high
            )
        ]

        if not cdr_residues:

            raise RuntimeError(
                f"{cdr_name}: "
                "no resolved residues "
                f"in IMGT {low}-{high}"
            )

        sequence = "".join(
            residue["aa"]
            for residue
            in cdr_residues
        )

        # This is the critical validation.
        # If it does not equal the official SAbDab2
        # CDR annotation, reject the complex.
        if (
            sequence
            != expected_sequence
        ):

            raise RuntimeError(
                f"{cdr_name}: "
                "structure/summary "
                "sequence mismatch; "
                f"structure={sequence}; "
                f"summary={expected_sequence}"
            )

        labels = [
            is_contact(
                residue,
                antigen_grid,
                cutoff,
            )
            for residue
            in cdr_residues
        ]

        records.append(
            {
                "sample_id":
                    None,

                "parent_id":
                    parent_id,

                "sabdab_instance_id":
                    instance_id,

                "chain_id":
                    chain,

                "cdr_type":
                    cdr_name,

                "sequence":
                    sequence,

                "label":
                    labels,

                "answer":
                    "".join(
                        map(
                            str,
                            labels,
                        )
                    ),

                "positive_residues":
                    int(
                        sum(
                            labels
                        )
                    ),

                "parent_chain_sequence":
                    parent_sequence,
            }
        )

    return records


# ============================================================
# One ParaEM manifest row
# ============================================================

def process_row(
    row,
    session,
    cache_dir,
    timeout,
    cutoff,
    allow_partial,
):
    manifest_id = str(
        row["pdb_code"]
    ).strip()

    pdb_id = ext_pdb_id(
        manifest_id
    )

    old_heavy = split_ids(
        row["Heavy_chain"]
    )

    old_light = split_ids(
        row["Light_chain"]
    )

    old_antigen = split_ids(
        row["ag"]
    )

    if len(
        old_heavy
    ) != 1:

        raise RuntimeError(
            "expected exactly one "
            "ParaEM heavy chain; "
            f"got={old_heavy}"
        )

    if len(
        old_light
    ) != 1:

        raise RuntimeError(
            "expected exactly one "
            "ParaEM light chain; "
            f"got={old_light}"
        )

    old_heavy = (
        old_heavy[0]
    )

    old_light = (
        old_light[0]
    )

    # --------------------------------------------------
    # Query official SAbDab2 PDB annotation
    # --------------------------------------------------

    entry = get_json(
        session,
        f"/pdb/{pdb_id}",
        timeout,
    )

    inventory = (
        chain_inventory(
            entry
        )
    )

    heavy_candidates = (
        map_old_chain(
            inventory,
            old_heavy,
            "H",
        )
    )

    light_candidates = (
        map_old_chain(
            inventory,
            old_light,
            "L",
        )
    )

    if not heavy_candidates:

        raise RuntimeError(
            f"cannot map original "
            f"H chain {old_heavy} "
            "to current SAbDab2; "
            f"inventory={inventory}"
        )

    if not light_candidates:

        raise RuntimeError(
            f"cannot map original "
            f"L chain {old_light} "
            "to current SAbDab2; "
            f"inventory={inventory}"
        )

    # --------------------------------------------------
    # Select exact SAbDab2 antibody instance
    # --------------------------------------------------

    (
        instance_id,
        heavy_chain,
        light_chain,
        full_instance,
    ) = select_instance(
        session,
        entry,
        heavy_candidates,
        light_candidates,
        timeout,
    )

    # --------------------------------------------------
    # Download official IMGT-numbered
    # antibody+antigen crop
    # --------------------------------------------------

    cache_path = (
        cache_dir
        /
        (
            f"{pdb_id}_"
            f"{heavy_chain}_"
            f"{light_chain}_"
            "abag.tar"
        )
    )

    tar_bytes = (
        download_instance_tar(
            session,
            pdb_id,
            heavy_chain,
            light_chain,
            cache_path,
            timeout,
        )
    )

    (
        cif_text,
        summary_rows,
        chosen_file,
    ) = read_archive(
        tar_bytes,
        pdb_id,
        heavy_chain,
        light_chain,
    )

    summary = (
        select_summary_row(
            summary_rows,
            heavy_chain,
            light_chain,
        )
    )

    # --------------------------------------------------
    # Antigen chain IDs from same SAbDab2 source
    # --------------------------------------------------

    antigen_field = (
        summary_value(
            summary,
            "antigen_chain",
            "antigen_chains",
            "Antigen_chain",
        )
    )

    antigen_chains = (
        split_antigen_chains(
            antigen_field
        )
    )

    if not antigen_chains:

        raise RuntimeError(
            "no antigen chains "
            "in SAbDab2 summary; "
            f"keys={list(summary.keys())}"
        )

    # --------------------------------------------------
    # Parse IMGT-numbered crop
    # --------------------------------------------------

    structure = (
        parse_atom_site(
            cif_text
        )
    )

    (
        ag_atoms,
        missing_antigen,
    ) = antigen_atoms(
        structure,
        antigen_chains,
    )

    if missing_antigen:

        raise RuntimeError(
            "antigen chains missing "
            "from SAbDab2 crop: "
            f"{missing_antigen}; "
            f"available={sorted(structure)}"
        )

    if not ag_atoms:

        raise RuntimeError(
            "no antigen heavy atoms "
            "found"
        )

    antigen_grid = (
        build_grid(
            ag_atoms,
            cutoff,
        )
    )

    # --------------------------------------------------
    # Extract six CDRs
    # --------------------------------------------------

    records = []

    errors = []

    try:

        records.extend(
            make_cdr_records(
                structure=
                    structure,

                chain=
                    heavy_chain,

                prefix=
                    "H",

                summary=
                    summary,

                antigen_grid=
                    antigen_grid,

                cutoff=
                    cutoff,

                parent_id=
                    manifest_id,

                instance_id=
                    instance_id,
            )
        )

    except Exception as exc:

        errors.append(
            f"H: {exc}"
        )

    try:

        records.extend(
            make_cdr_records(
                structure=
                    structure,

                chain=
                    light_chain,

                prefix=
                    "L",

                summary=
                    summary,

                antigen_grid=
                    antigen_grid,

                cutoff=
                    cutoff,

                parent_id=
                    manifest_id,

                instance_id=
                    instance_id,
            )
        )

    except Exception as exc:

        errors.append(
            f"L: {exc}"
        )

    # --------------------------------------------------
    # Strict final external set
    # --------------------------------------------------

    if (
        not allow_partial
        and len(records) != 6
    ):

        raise RuntimeError(
            "strict external set "
            "requires exactly 6/6 CDRs; "
            f"got={len(records)}/6; "
            +
            " | ".join(
                errors
            )
        )

    if not records:

        raise RuntimeError(
            "zero usable CDRs; "
            +
            " | ".join(
                errors
            )
        )

    audit = {
        "manifest_pdb":
            manifest_id,

        "pdb_id":
            pdb_id,

        "paraem_H":
            old_heavy,

        "paraem_L":
            old_light,

        "paraem_antigen":
            ";".join(
                old_antigen
            ),

        "mapped_H":
            heavy_chain,

        "mapped_L":
            light_chain,

        "instance_id":
            instance_id,

        "sabdab_antigen":
            "|".join(
                antigen_chains
            ),

        "all_cdr_coords_resolved":
            full_instance.get(
                "all_cdr_coords_resolved"
            ),

        "archive_structure":
            chosen_file,

        "valid_cdrs":
            len(records),

        "positive_residues":
            int(
                sum(
                    sum(
                        record[
                            "label"
                        ]
                    )
                    for record
                    in records
                )
            ),

        "errors":
            " | ".join(
                errors
            ),
    }

    return (
        records,
        audit,
    )


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    external_csv = Path(
        args.external_csv
    )

    out_dir = Path(
        args.out_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_dir = (
        out_dir
        /
        "sabdab2_instance_archives"
    )

    cache_dir.mkdir(
        exist_ok=True
    )

    df = pd.read_csv(
        external_csv
    )

    required = {
        "pdb_code",
        "Light_chain",
        "Heavy_chain",
        "ag",
    }

    missing = (
        required
        - set(
            df.columns
        )
    )

    if missing:

        raise RuntimeError(
            "CSV missing columns: "
            f"{sorted(missing)}"
        )

    if args.max_rows > 0:

        df = df.head(
            args.max_rows
        )

    session = (
        requests.Session()
    )

    records = []

    audits = []

    failures = []

    next_sample_id = (
        30_000_000
    )

    print(
        f"[INPUT] rows="
        f"{len(df)}"
    )

    for (
        i,
        (
            _,
            row,
        ),
    ) in enumerate(
        df.iterrows(),
        1,
    ):

        try:

            (
                row_records,
                audit,
            ) = process_row(
                row=
                    row,

                session=
                    session,

                cache_dir=
                    cache_dir,

                timeout=
                    args.timeout,

                cutoff=
                    args.contact_cutoff,

                allow_partial=
                    args.allow_partial,
            )

            for record in (
                row_records
            ):

                record[
                    "sample_id"
                ] = (
                    next_sample_id
                )

                next_sample_id += 1

            records.extend(
                row_records
            )

            audits.append(
                audit
            )

            print(
                f"[OK] "
                f"{i:03d}/{len(df)} "
                f"{audit['pdb_id']} "
                f"{audit['paraem_H']}/"
                f"{audit['paraem_L']} "
                f"-> "
                f"{audit['mapped_H']}/"
                f"{audit['mapped_L']} "
                f"CDRs="
                f"{len(row_records)}/6 "
                f"pos="
                f"{audit['positive_residues']}"
            )

        except Exception as exc:

            failure = {
                "row":
                    int(
                        i - 1
                    ),

                "pdb_code":
                    row.get(
                        "pdb_code"
                    ),

                "Heavy_chain":
                    row.get(
                        "Heavy_chain"
                    ),

                "Light_chain":
                    row.get(
                        "Light_chain"
                    ),

                "error":
                    repr(
                        exc
                    ),
            }

            failures.append(
                failure
            )

            print(
                f"[FAIL] "
                f"{i:03d}/{len(df)} "
                f"{row.get('pdb_code')}: "
                f"{exc}"
            )

        time.sleep(
            args.sleep
        )

    if not records:

        raise RuntimeError(
            "no valid external "
            "CDR records generated"
        )

    # --------------------------------------------------
    # JSONL
    # --------------------------------------------------

    jsonl_path = (
        out_dir
        /
        "paraem_external_cdr_final.jsonl"
    )

    with open(
        jsonl_path,
        "w",
    ) as f:

        for record in records:

            f.write(
                json.dumps(
                    record
                )
                + "\n"
            )

    # --------------------------------------------------
    # CSV
    # --------------------------------------------------

    csv_rows = []

    for record in records:

        x = dict(
            record
        )

        x["label"] = (
            json.dumps(
                x["label"]
            )
        )

        csv_rows.append(
            x
        )

    pd.DataFrame(
        csv_rows
    ).to_csv(
        out_dir
        /
        "paraem_external_cdr_final.csv",
        index=False,
    )

    # --------------------------------------------------
    # Audits
    # --------------------------------------------------

    pd.DataFrame(
        audits
    ).to_csv(
        out_dir
        /
        "complex_audit.csv",
        index=False,
    )

    pd.DataFrame(
        failures
    ).to_csv(
        out_dir
        /
        "failures.csv",
        index=False,
    )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    labels = [
        label
        for record
        in records
        for label
        in record["label"]
    ]

    counts = (
        pd.Series(
            [
                record[
                    "cdr_type"
                ]
                for record
                in records
            ]
        )
        .value_counts()
        .sort_index()
        .to_dict()
    )

    summary = {
        "manifest_rows_processed":
            int(
                len(df)
            ),

        "accepted_complexes":
            int(
                len(audits)
            ),

        "failed_complexes":
            int(
                len(failures)
            ),

        "cdr_samples":
            int(
                len(records)
            ),

        "cdr_counts":
            {
                str(key):
                    int(value)
                for (
                    key,
                    value,
                )
                in counts.items()
            },

        "cdr_residues":
            int(
                len(labels)
            ),

        "positive_residues":
            int(
                sum(labels)
            ),

        "positive_rate":
            (
                float(
                    sum(labels)
                    / len(labels)
                )
                if labels
                else None
            ),

        "contact_cutoff_A":
            float(
                args.contact_cutoff
            ),

        "strict_complete_six_cdr":
            bool(
                not args.allow_partial
            ),
    }

    with open(
        out_dir
        /
        "summary.json",
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print(
        "\n========== SUMMARY =========="
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
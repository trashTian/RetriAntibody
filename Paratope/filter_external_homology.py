#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--atue_jsonl",
        default=(
            "/HARD-DATA/GPJ/Datas/AIR_dataset/"
            "Paratope.germline.jsonl"
        ),
    )

    p.add_argument(
        "--external_jsonl",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/results/"
            "paratope_paraem_external_final/"
            "paraem_external_cdr_final.jsonl"
        ),
    )

    p.add_argument(
        "--out_dir",
        default=(
            "/HARD-DATA/GPJ/AIDD_4_immune/UnifyLLM/results/"
            "paratope_paraem_external_atue95"
        ),
    )

    p.add_argument(
        "--identity_threshold",
        type=float,
        default=0.95,
    )

    return p.parse_args()


# ============================================================
# Exact pure-Python Levenshtein distance
#
# Myers bit-vector algorithm.
# Very fast for antibody variable domains (~100-140 aa).
# No BioPython / rapidfuzz / cd-hit required.
# ============================================================

def levenshtein_distance(a, b):
    if a == b:
        return 0

    if not a:
        return len(b)

    if not b:
        return len(a)

    # Use the shorter sequence as the bit-vector pattern.
    if len(a) > len(b):
        a, b = b, a

    m = len(a)

    peq = {}

    for i, char in enumerate(a):
        peq[char] = (
            peq.get(char, 0)
            | (1 << i)
        )

    mask = (
        (1 << m)
        - 1
    )

    pv = mask
    mv = 0
    score = m

    last = (
        1 << (m - 1)
    )

    for char in b:
        eq = peq.get(
            char,
            0,
        )

        xv = (
            eq | mv
        )

        xh = (
            (
                (
                    (eq & pv)
                    + pv
                )
                ^ pv
            )
            | eq
        )

        ph = (
            mv
            | ~(
                xh | pv
            )
        )

        mh = (
            pv & xh
        )

        if ph & last:
            score += 1

        elif mh & last:
            score -= 1

        ph = (
            (
                ph << 1
            )
            | 1
        ) & mask

        mh = (
            mh << 1
        ) & mask

        pv = (
            mh
            | ~(
                xv | ph
            )
        ) & mask

        mv = (
            ph & xv
        )

    return score


def global_identity(a, b):
    """
    Conservative global edit identity:

        identity =
        1 - edit_distance / max(len(a), len(b))

    At 95% this behaves as a strict near-identity filter.
    """

    a = str(a).strip().upper()
    b = str(b).strip().upper()

    if not a or not b:
        return 0.0

    distance = (
        levenshtein_distance(
            a,
            b,
        )
    )

    return (
        1.0
        - distance
        / max(
            len(a),
            len(b),
        )
    )


# ============================================================
# Read ATUE
# ============================================================

def read_atue(path):
    rows = []

    with open(path) as f:
        for line_no, line in enumerate(
            f,
            1,
        ):
            line = line.strip()

            if not line:
                continue

            x = json.loads(
                line
            )

            if (
                "sequence" not in x
                or "cdrs" not in x
            ):
                raise RuntimeError(
                    f"ATUE line {line_no}: "
                    "missing sequence/cdrs"
                )

            rows.append(x)

    if len(rows) != 1662:
        print(
            "[WARN] Expected 1662 ATUE rows, "
            f"found {len(rows)}"
        )

    if len(rows) % 6 != 0:
        raise RuntimeError(
            "ATUE row count is not divisible by 6."
        )

    antibodies = []

    # --------------------------------------------------
    # ATUE/Parapred ordering:
    #
    # each antibody = six consecutive CDR records
    # first 3 = VH CDR1/2/3
    # last  3 = VL CDR1/2/3
    #
    # Validate this instead of blindly assuming it.
    # --------------------------------------------------

    for start in range(
        0,
        len(rows),
        6,
    ):
        block = rows[
            start:
            start + 6
        ]

        antibody_id = (
            start // 6
        )

        h_rows = block[:3]
        l_rows = block[3:]

        h_sequences = {
            str(x["sequence"])
            .strip()
            .upper()
            for x in h_rows
        }

        l_sequences = {
            str(x["sequence"])
            .strip()
            .upper()
            for x in l_rows
        }

        if len(h_sequences) != 1:
            raise RuntimeError(
                f"ATUE antibody {antibody_id}: "
                f"first three rows do not share "
                f"one sequence: {h_sequences}"
            )

        if len(l_sequences) != 1:
            raise RuntimeError(
                f"ATUE antibody {antibody_id}: "
                f"last three rows do not share "
                f"one sequence: {l_sequences}"
            )

        vh = next(
            iter(h_sequences)
        )

        vl = next(
            iter(l_sequences)
        )

        # Verify every CDR occurs within its parent chain.
        for x in h_rows:
            cdr = (
                str(x["cdrs"])
                .strip()
                .upper()
            )

            if cdr not in vh:
                raise RuntimeError(
                    f"ATUE antibody {antibody_id}: "
                    f"heavy CDR {cdr} not found in VH"
                )

        for x in l_rows:
            cdr = (
                str(x["cdrs"])
                .strip()
                .upper()
            )

            if cdr not in vl:
                raise RuntimeError(
                    f"ATUE antibody {antibody_id}: "
                    f"light CDR {cdr} not found in VL"
                )

        antibodies.append(
            {
                "atue_id":
                    antibody_id,

                "VH":
                    vh,

                "VL":
                    vl,

                "VH_length":
                    len(vh),

                "VL_length":
                    len(vl),
            }
        )

    print(
        f"[ATUE] reconstructed antibodies = "
        f"{len(antibodies)}"
    )

    print(
        f"[ATUE] unique VH = "
        f"{len(set(x['VH'] for x in antibodies))}"
    )

    print(
        f"[ATUE] unique VL = "
        f"{len(set(x['VL'] for x in antibodies))}"
    )

    return antibodies


# ============================================================
# Read external ParaEM strict set
# ============================================================

def read_external(path):
    rows = []

    with open(path) as f:
        for line_no, line in enumerate(
            f,
            1,
        ):
            line = line.strip()

            if not line:
                continue

            x = json.loads(
                line
            )

            required = {
                "sample_id",
                "parent_id",
                "sabdab_instance_id",
                "cdr_type",
                "sequence",
                "label",
                "parent_chain_sequence",
            }

            missing = (
                required
                - set(x)
            )

            if missing:
                raise RuntimeError(
                    f"External line {line_no}: "
                    f"missing {sorted(missing)}"
                )

            rows.append(x)

    # Do NOT group only by PDB:
    # one PDB can contain several antibody instances.
    groups = defaultdict(
        list
    )

    for x in rows:
        key = (
            str(
                x["parent_id"]
            ),
            str(
                x[
                    "sabdab_instance_id"
                ]
            ),
        )

        groups[key].append(x)

    antibodies = []

    for (
        parent_id,
        instance_id,
    ), records in groups.items():

        if len(records) != 6:
            raise RuntimeError(
                f"{parent_id}/{instance_id}: "
                f"expected 6 records, "
                f"found {len(records)}"
            )

        cdr_types = {
            x["cdr_type"]
            for x in records
        }

        expected = {
            "H1",
            "H2",
            "H3",
            "L1",
            "L2",
            "L3",
        }

        if cdr_types != expected:
            raise RuntimeError(
                f"{parent_id}/{instance_id}: "
                f"bad CDR types {cdr_types}"
            )

        h_parent = {
            str(
                x[
                    "parent_chain_sequence"
                ]
            )
            .strip()
            .upper()
            for x in records
            if str(
                x["cdr_type"]
            ).startswith("H")
        }

        l_parent = {
            str(
                x[
                    "parent_chain_sequence"
                ]
            )
            .strip()
            .upper()
            for x in records
            if str(
                x["cdr_type"]
            ).startswith("L")
        }

        if len(h_parent) != 1:
            raise RuntimeError(
                f"{parent_id}/{instance_id}: "
                f"expected one external VH, "
                f"got {len(h_parent)}"
            )

        if len(l_parent) != 1:
            raise RuntimeError(
                f"{parent_id}/{instance_id}: "
                f"expected one external VL, "
                f"got {len(l_parent)}"
            )

        vh = next(
            iter(h_parent)
        )

        vl = next(
            iter(l_parent)
        )

        antibodies.append(
            {
                "key":
                    (
                        parent_id,
                        instance_id,
                    ),

                "parent_id":
                    parent_id,

                "instance_id":
                    instance_id,

                "VH":
                    vh,

                "VL":
                    vl,

                "records":
                    records,
            }
        )

    print(
        f"[EXTERNAL] reconstructed antibodies = "
        f"{len(antibodies)}"
    )

    return antibodies


# ============================================================
# Homology audit
# ============================================================

def audit_one(
    external,
    atue,
    threshold,
):
    ext_h = (
        external["VH"]
    )

    ext_l = (
        external["VL"]
    )

    best_h_identity = -1.0
    best_h_id = None

    best_l_identity = -1.0
    best_l_id = None

    best_pair_identity = -1.0
    best_pair_id = None

    for train in atue:

        h_identity = (
            global_identity(
                ext_h,
                train["VH"],
            )
        )

        l_identity = (
            global_identity(
                ext_l,
                train["VL"],
            )
        )

        if (
            h_identity
            > best_h_identity
        ):
            best_h_identity = (
                h_identity
            )

            best_h_id = (
                train["atue_id"]
            )

        if (
            l_identity
            > best_l_identity
        ):
            best_l_identity = (
                l_identity
            )

            best_l_id = (
                train["atue_id"]
            )

        # Paired identity for audit only.
        #
        # We do NOT use this looser statistic
        # as the primary exclusion criterion.
        h_dist = (
            levenshtein_distance(
                ext_h,
                train["VH"],
            )
        )

        l_dist = (
            levenshtein_distance(
                ext_l,
                train["VL"],
            )
        )

        denom = (
            max(
                len(ext_h),
                len(train["VH"]),
            )
            +
            max(
                len(ext_l),
                len(train["VL"]),
            )
        )

        pair_identity = (
            1.0
            - (
                h_dist
                + l_dist
            )
            / denom
        )

        if (
            pair_identity
            > best_pair_identity
        ):
            best_pair_identity = (
                pair_identity
            )

            best_pair_id = (
                train["atue_id"]
            )

    remove_h = (
        best_h_identity
        >= threshold
    )

    remove_l = (
        best_l_identity
        >= threshold
    )

    remove = (
        remove_h
        or remove_l
    )

    if remove_h and remove_l:
        reason = (
            "VH>=threshold;VL>=threshold"
        )

    elif remove_h:
        reason = (
            "VH>=threshold"
        )

    elif remove_l:
        reason = (
            "VL>=threshold"
        )

    else:
        reason = (
            "PASS"
        )

    return {
        "parent_id":
            external[
                "parent_id"
            ],

        "instance_id":
            external[
                "instance_id"
            ],

        "VH_length":
            len(ext_h),

        "VL_length":
            len(ext_l),

        "max_VH_identity":
            float(
                best_h_identity
            ),

        "nearest_VH_ATUE_id":
            best_h_id,

        "max_VL_identity":
            float(
                best_l_identity
            ),

        "nearest_VL_ATUE_id":
            best_l_id,

        "max_paired_identity":
            float(
                best_pair_identity
            ),

        "nearest_pair_ATUE_id":
            best_pair_id,

        "threshold":
            float(
                threshold
            ),

        "remove":
            bool(
                remove
            ),

        "reason":
            reason,
    }


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    out_dir = Path(
        args.out_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=" * 80
    )

    print(
        "ATUE-relative ParaEM external "
        "homology filtering"
    )

    print(
        "=" * 80
    )

    print(
        f"[THRESHOLD] "
        f"{args.identity_threshold:.3f}"
    )

    # --------------------------------------------------
    # Load data
    # --------------------------------------------------

    atue = read_atue(
        args.atue_jsonl
    )

    external = (
        read_external(
            args.external_jsonl
        )
    )

    # Hard checks.
    assert len(atue) == 277, (
        len(atue)
    )

    assert len(external) == 236, (
        len(external)
    )

    # --------------------------------------------------
    # Audit
    # --------------------------------------------------

    audit_rows = []

    kept_keys = set()

    removed_keys = set()

    for i, ext in enumerate(
        external,
        1,
    ):
        result = audit_one(
            ext,
            atue,
            args.identity_threshold,
        )

        key = ext["key"]

        if result["remove"]:
            removed_keys.add(
                key
            )
        else:
            kept_keys.add(
                key
            )

        audit_rows.append(
            result
        )

        print(
            f"[{i:03d}/{len(external)}] "
            f"{ext['parent_id']} "
            f"H={result['max_VH_identity']:.4f} "
            f"L={result['max_VL_identity']:.4f} "
            f"pair={result['max_paired_identity']:.4f} "
            f"=> "
            f"{'REMOVE' if result['remove'] else 'KEEP'}"
        )

    # --------------------------------------------------
    # Save homology audit
    # --------------------------------------------------

    audit_csv = (
        out_dir
        / "homology_audit.csv"
    )

    with open(
        audit_csv,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                audit_rows[
                    0
                ].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            audit_rows
        )

    # --------------------------------------------------
    # Save filtered JSONL
    # --------------------------------------------------

    kept_records = []

    removed_records = []

    for ext in external:

        if ext["key"] in kept_keys:
            kept_records.extend(
                ext["records"]
            )

        else:
            removed_records.extend(
                ext["records"]
            )

    kept_jsonl = (
        out_dir
        / "paraem_external_atue95_filtered.jsonl"
    )

    with open(
        kept_jsonl,
        "w",
    ) as f:

        for x in kept_records:
            f.write(
                json.dumps(x)
                + "\n"
            )

    removed_jsonl = (
        out_dir
        / "paraem_external_atue95_removed.jsonl"
    )

    with open(
        removed_jsonl,
        "w",
    ) as f:

        for x in removed_records:
            f.write(
                json.dumps(x)
                + "\n"
            )

    # --------------------------------------------------
    # Save FASTA for transparency
    # --------------------------------------------------

    with open(
        out_dir
        / "atue_277_VH_VL.fasta",
        "w",
    ) as f:

        for x in atue:

            f.write(
                f">ATUE_{x['atue_id']:03d}_VH\n"
                f"{x['VH']}\n"
            )

            f.write(
                f">ATUE_{x['atue_id']:03d}_VL\n"
                f"{x['VL']}\n"
            )

    with open(
        out_dir
        / "external_kept_VH_VL.fasta",
        "w",
    ) as f:

        for ext in external:

            if (
                ext["key"]
                not in kept_keys
            ):
                continue

            tag = (
                str(
                    ext[
                        "instance_id"
                    ]
                )
                .replace(
                    " ",
                    "_",
                )
            )

            f.write(
                f">{ext['parent_id']}|{tag}|VH\n"
                f"{ext['VH']}\n"
            )

            f.write(
                f">{ext['parent_id']}|{tag}|VL\n"
                f"{ext['VL']}\n"
            )

    # --------------------------------------------------
    # Final checks
    # --------------------------------------------------

    if (
        len(kept_records)
        != 6
        * len(kept_keys)
    ):
        raise RuntimeError(
            "Filtered data lost six-CDR structure."
        )

    counts = Counter(
        x["cdr_type"]
        for x in kept_records
    )

    expected_types = {
        "H1",
        "H2",
        "H3",
        "L1",
        "L2",
        "L3",
    }

    if (
        set(counts)
        != expected_types
    ):
        raise RuntimeError(
            f"Bad filtered CDR types: "
            f"{counts}"
        )

    for cdr_type in (
        expected_types
    ):
        if (
            counts[
                cdr_type
            ]
            != len(
                kept_keys
            )
        ):
            raise RuntimeError(
                f"{cdr_type}: "
                f"{counts[cdr_type]} "
                f"!= "
                f"{len(kept_keys)}"
            )

    # --------------------------------------------------
    # Identity distributions
    # --------------------------------------------------

    max_h = [
        x[
            "max_VH_identity"
        ]
        for x in audit_rows
    ]

    max_l = [
        x[
            "max_VL_identity"
        ]
        for x in audit_rows
    ]

    max_pair = [
        x[
            "max_paired_identity"
        ]
        for x in audit_rows
    ]

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    summary = {
        "atue_antibodies":
            len(atue),

        "external_before_filter":
            len(external),

        "identity_threshold":
            args.identity_threshold,

        "filter_rule":
            (
                "remove external antibody "
                "if max corresponding-chain "
                "global edit identity >= threshold "
                "for either VH or VL"
            ),

        "external_removed":
            len(
                removed_keys
            ),

        "external_kept":
            len(
                kept_keys
            ),

        "cdr_samples_kept":
            len(
                kept_records
            ),

        "cdr_counts_kept":
            dict(
                sorted(
                    counts.items()
                )
            ),

        "max_VH_identity_range":
            [
                min(max_h),
                max(max_h),
            ],

        "max_VL_identity_range":
            [
                min(max_l),
                max(max_l),
            ],

        "max_paired_identity_range":
            [
                min(max_pair),
                max(max_pair),
            ],

        "output_jsonl":
            str(
                kept_jsonl
            ),

        "audit_csv":
            str(
                audit_csv
            ),
    }

    with open(
        out_dir
        / "summary.json",
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "FINAL SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        "\nSTRICT 6-CDR FILTERED "
        "DATASET CHECK: PASS"
    )


if __name__ == "__main__":
    main()
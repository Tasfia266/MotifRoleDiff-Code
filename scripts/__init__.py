"""Reproduction scripts.

Run each as a module from the repository root, e.g.::

    python -m scripts.tokenize_dataset --dataset qm9

======================================= ====================================
Script                                  Produces
======================================= ====================================
``tokenize_dataset``                    the tokenized corpus every other step reads
``derive_schedule``                     the exponents (Fig. 1b); RQ2
``eta_sensitivity``                     Table S5
``role_report``                         Tables 2, S2, S3; RQ1
``motif_locality_report``               Table S9, Figure 3; RQ4
``plot_schedule``                       schedule visualization
``upload_to_hf``                        optional checkpoint publishing
======================================= ====================================

Generation metrics (Tables 3, 4, S1, S4, S7 and Figure 2) come from
``python -m motifrole_diff.cli.evaluate``.
"""

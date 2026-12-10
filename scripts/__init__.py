"""Reproduction scripts.

Run each as a module from the repository root, e.g.::

    python -m scripts.tokenize_dataset --dataset qm9

======================================= ====================================
Script                                  Produces
======================================= ====================================
``tokenize_dataset``                    the tokenized corpus every other step reads
``derive_schedule``                     the exponents (Fig. 1b); RQ2
``eta_sensitivity``                     Table S4
``measure_role_heterogeneity``                         Table 2 and the RQ1 impact figures
``evaluate_motif_locality``               Table S6, Figure 3; RQ4
``verify_masking_budget``                       realized masking budgets per condition
``plot_schedule``                       schedule visualization
======================================= ====================================

Generation metrics (Tables 3, 4, 5, 6, S1-S3 and Figure 2) come from
``python -m motifrole_diff.cli.evaluate``.
"""

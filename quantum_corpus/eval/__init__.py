"""
quantum_corpus.eval
===================
Optional, self-contained diagnostics for the public corpus utilities.

The private-corpus QA builders and runners that previously lived here were
removed in the 0.5.0 preparation because they depended on frozen artifacts
(databases, QA JSONL files, manifests) that are not part of the public
package. The remaining modules are standalone:

* ``build_canaries.py``      -  synthetic canary fixture generator/checker.
* ``test_stable_identity.py`` -  three stability checks for content identity.
* ``test_fusion_sensitivity.py`` - diagnostic for the optional hybrid retriever.

They can be run directly with ``python -m quantum_corpus.eval.<module>``.
"""

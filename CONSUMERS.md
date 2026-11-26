# Consumer compatibility

`scripts/consumer_matrix.sh [--ignored] RUMP CRYPTOGRAPHY ENTROPY FACTORING`
checks the specified sibling revisions in isolated checkouts and target
directories. It runs cryptography with default and all features, entropy
with default and minimal features, and factoring. The factoring dependency
check verifies that rump's `wipe` feature is absent from its graph.

`--ignored` also runs the ignored cryptography tests and rump's ignored
correctness tests (AKS stress and Barrett correction search). Rump's ignored
timing probes are not part of that correctness check. Each result applies
to the exact revisions and features supplied to the script.

## Sparse-matrix fixture

`tests/data/index_calculus_62.txt` contains 62 columns over `GF(524351)`
from an index-calculus discrete logarithm modulo `p = 1048703`. It records
the pruned matrix and a kernel vector. The test checks the recorded vector
and requires the solver's result to span the same line. The fixture
exercises the entry distribution produced by a factor base alongside the
constructed arithmetic cases.

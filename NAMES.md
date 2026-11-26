# Public API

The package is `rust-mp`; its library is `rump`. `BigInt`, `BigUint`, and
`Sign` are exported at the crate root. The remaining public interfaces are
grouped by mathematical domain:

| Module | Interfaces |
|---|---|
| `integer` | `ParseBigIntError`, `WordReciprocal` |
| `modular` | Montgomery and Barrett contexts, residues and scratch space; modular powers, inverses and square roots; fixed-width Montgomery arithmetic |
| `number_theory` | GCD, symbols, primality, CRT, rational reconstruction, valuations, product/remainder trees and smoothness decomposition |
| `polynomial` | `PolyZ`, `PolyMod`, `HenselSquareRoot`, numerical roots and real factorization |
| `finite_field` | `Gf2m`, arithmetic over binary extension fields |
| `gf2` | Dense and sparse null spaces, structured filtering, Block Lanczos, block Wiedemann and its separate stages |
| `gfp` | `Field`, `SparseMatrix`, `Kernel`, `kernel_vector`, `minimal_polynomial` |
| `lattice` | LLL, weighted Gauss reduction, exact-form enumeration, Bareiss determinant |
| `parallelism` | Thread budgets, ordered parallel mapping and measured gather costs |
| `random` | `RandomSource` and sampling functions driven by caller-supplied bytes |

[MANUAL.md](MANUAL.md) gives worked examples. The module documentation and
Rust signatures specify each operation's errors, ownership and cost.

Allocating arithmetic uses mathematical verbs such as `add` and `mul`.
Assignment operators mutate their receiver; `_into` methods write into
caller-owned storage. Modular operations use the `mod_` prefix, while
residue methods operate within their context. Sampling chooses no entropy
source. Arithmetic is variable-time; the optional `wipe` feature scrubs
specified buffers without making those operations constant-time.

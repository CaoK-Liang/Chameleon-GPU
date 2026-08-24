# Third-Party Dependencies

PhantomFHE is the required CKKS backend. It may be placed at
`third_party/phantom-fhe` or kept in an external source/install directory. Set
`PHANTOM_ROOT` and pass the same path through
`CHAMELEON_PHANTOM_FHE_ROOT` during CMake configuration.

EzPC/SCI is optional and is used only by the two-party build. It may be placed
at `third_party/EzPC` or selected with `EZPC_ROOT` and
`SCI_INSTALL_PREFIX`.

Preserve each dependency's upstream license, copyright, and attribution files
when preparing a redistributable source package.

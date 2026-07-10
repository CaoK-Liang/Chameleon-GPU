# Chameleon-GPU Third-Party Sources

Chameleon-GPU no longer vendors or builds SEAL, HEXL, or CPU BLAS dependencies.
The supported FHE runtime dependency is PhantomFHE, expected by default at:

```text
/root/phantom-fhe-main
```

Keep this directory empty unless a future GPU-only dependency is intentionally
vendored here. Prefer external source roots, as with PhantomFHE, so the default
build graph stays easy to scan for forbidden legacy libraries.

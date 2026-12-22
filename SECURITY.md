# Security

Please report a security problem privately, through **Report a vulnerability**
on this repository's Security tab, rather than in a public issue. Only the
latest version is supported.

Useful reports include a website being able to control or read from a running
`m11lab ui`, a file outside the capture folder being readable through it, and a
crafted firmware, JPEG, PNG or `.cube` file that crashes the native code or
exhausts memory.

`m11lab ui` has no login. Anyone who can reach the address you give `--host`
can use it, so keep the default on networks you don't trust. `m11lab boot
--script` runs the Python file you name, so only use scripts you trust.

**Do not attach firmware**, or anything extracted from it. Describe the file by
version and SHA-256 instead. Problems in Leica's own firmware should go to
Leica, not here.

"""Entry module for the sampler child process (keeps runpy re-import clean)."""

from ._sampler import main

if __name__ == "__main__":
    raise SystemExit(main())

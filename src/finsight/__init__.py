"""finsight-llm: grounded Q&A over SEC 10-K filings."""

from importlib.metadata import version

# Set in pyproject.toml only; a release tag must match it (deploy.yml).
__version__ = version("finsight-llm")

from pathlib import Path

from ancsimulation.scatter.config import ConfigFreqDomainSFE, ConfigMethodFreqDomainSFE

root_dir = Path("results/freqdomainsfe")
ConfigMethodFreqDomainSFE.delete_duplicated_result(root_dir)

import datetime
from pathlib import Path
import numpy as np
import shutil
from tqdm import tqdm

from ancsimulation.scatter.config import (
    ConfigFreqDomainANC,
    ConfigFreqDomainSFE,
    ConfigMethodFreqDomainSFE,
    ConfigParamsFreqDomainANC,
    ConfigPlotFreqDomainANC,
    ConfigPlotPos,
)
from ancsimulation.scatter.plot import plot_pos, plot_anc, plot_dist
from ancsimulation.scatter.utilities import rel2abs

from ancsimulation.scatter.simulator_time_domain import SimulatorTimeDomainANC


class ConfigTimeDomainANC:
    """
    Config class for time domain ANC simulation.
    This mimics minimal configuration needed for SimulatorTimeDomainANC.
    """

    def __init__(self):
        self.num_update = 20000
        self.filter_length = 64
        self.num_err = 32
        self.num_spk = 25
        self.mu_init = 1e-3
        self.noise_power = 1e-6
        self.amplitude = 1.0


def main():
    # Configuration
    config = ConfigTimeDomainANC()

    # Initialize simulator
    sim = SimulatorTimeDomainANC(config)

    # Create output directory for storing results and figures
    output_dir_path = rel2abs(Path("src/figures")) / (datetime.datetime.now().strftime("%Y%m%d%H%M%S") + "_time_domain_exp")
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # Run simulation
    sim.run()

    # Get simulation results
    results = sim.get_results()

    # Save a copy of this script for reference
    current_file_path = Path(__file__)
    shutil.copy(current_file_path, output_dir_path / current_file_path.name)

    # Plot error signal for first error microphone channel
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 4))
    plt.plot(results["error_signal"][0])
    plt.title("Error Signal (Channel 0)")
    plt.xlabel("Sample")
    plt.ylabel("Error Amplitude")
    plt.grid()
    plt.savefig(output_dir_path / "error_signal_channel0.png")
    plt.close()

    # Plot filter weights magnitude for first speaker channel
    plt.figure(figsize=(10, 4))
    plt.plot(np.abs(results["filter_weights"][0]))
    plt.title("Filter Weights Magnitude (Speaker 0)")
    plt.xlabel("Filter Tap Index")
    plt.ylabel("Magnitude")
    plt.grid()
    plt.savefig(output_dir_path / "filter_weights_speaker0.png")
    plt.close()

    print(f"Time-domain FxLMS simulation completed. Results saved in: {output_dir_path}")

if __name__ == "__main__":
    main()

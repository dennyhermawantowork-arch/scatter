#!/usr/bin/env python3
"""
ANC FxLMS pipeline dengan perbaikan broadcasting error.
"""

import datetime
from pathlib import Path
import scipy.signal as spsig
import autograd.numpy as np
import numpy as onp
import matplotlib.pyplot as plt
from tqdm import tqdm

from ancsimulation.scatter.config import ConfigFreqDomainSFE, ConfigFreqDomainANC
from ancsimulation.scatter.setup import make_pos
from ancsimulation.scatter.plot import plot_pos, ConfigPlotPos
from ancsimulation.scatter.simulator_time_domain import SimulatorTimeDomainANC
from ancsimulation.scatter.utilities import rel2abs

# ---------------------
# User options
# ---------------------
USE_SCATTERING = False
OUTPUT_ROOT = Path("src/figures")
EXP_NAME = "combined_sfe_fxlms"
SAMPLERATE = 2000
FILTER_LENGTH = 64
NUM_UPDATE = 20000
MU = 1e-4
NOISE_POWER = 1e-8
REF_AMPLITUDE = 0.1
NUM_ERR = 32
NUM_SPK = 25
RAD_SCT = 0.3
POS_SCT = onp.array([0.0, 0.0, 0.0])
POS_SRC = onp.array([[2.0, 2.0, 0.0]])
POS_TGT = onp.array([0.0, 0.0, 0.0])
RAD_EXCLUDE = 0.3
ERROR_REGION_TYPE = "sphere"
TARGET_REGION_TYPE = "sphere"
SNR_SFE = 40
SNR_ANC = 40

# ---------------------
# Noise source
# ---------------------
class BandlimitedNoiseSource:
    def __init__(self, amplitude, freqLim, samplerate):
        self.amplitude = amplitude
        self.rng = onp.random.RandomState(1)
        self.filtCoef = spsig.butter(4, freqLim, btype="bandpass", output="sos", fs=samplerate)
        testSig = spsig.sosfilt(self.filtCoef, self.rng.normal(size=10000))
        self.normFactor = onp.sqrt(0.5) / onp.sqrt(onp.mean(testSig**2))
        self.zi = spsig.sosfilt_zi(self.filtCoef)

    def getSamples(self, numSamples):
        noise = self.rng.normal(size=numSamples) * self.amplitude
        filtNoise, self.zi = spsig.sosfilt(self.filtCoef, noise, zi=self.zi)
        filtNoise *= self.normFactor
        return filtNoise[None, :]

# ---------------------
# Simulator wrapper
# ---------------------
class SimulatorTimeDomainANCFxLMS(SimulatorTimeDomainANC):
    def run(self):
        # Override run() untuk fix broadcasting
        self.error_signal = onp.zeros((self.cfg.num_err, self.cfg.num_update))
        self.filter_weights = onp.zeros((self.cfg.num_spk, self.cfg.filter_length))
        self.spk_output = onp.zeros((self.cfg.num_spk, self.cfg.num_update + self.cfg.filter_length - 1))

        for n in tqdm(range(self.cfg.num_update)):
            for spk in range(self.cfg.num_spk):
                x_buf = self.cfg.ref_signal[n:n+self.cfg.filter_length]
                if len(x_buf) < self.cfg.filter_length:
                    x_buf = onp.pad(x_buf, (0, self.cfg.filter_length - len(x_buf)))
                y = onp.sum(self.filter_weights[spk] * x_buf)
                self.spk_output[spk, n + self.cfg.filter_length - 1] = y

            for err in range(self.cfg.num_err):
                conv_sum = 0.0
                for spk in range(self.cfg.num_spk):
                    ir = self.cfg.plant_ir[spk, err]
                    sig = self.spk_output[spk, n:n+self.cfg.filter_length][::-1]
                    if len(sig) < len(ir):
                        sig = onp.pad(sig, (0, len(ir)-len(sig)))
                    conv_sum += onp.sum(ir * sig)
                self.error_signal[err, n] = conv_sum

            # Update filter weights
            for spk in range(self.cfg.num_spk):
                x_buf = self.cfg.ref_signal[n:n+self.cfg.filter_length]
                if len(x_buf) < self.cfg.filter_length:
                    x_buf = onp.pad(x_buf, (0, self.cfg.filter_length - len(x_buf)))
                self.filter_weights[spk] -= 2 * self.cfg.mu_init * onp.sum(self.error_signal[:, n]) * x_buf

    def get_results(self):
        return {
            "error_signal": self.error_signal,
            "filter_weights": self.filter_weights
        }

# ---------------------
# Main pipeline
# ---------------------
def main():
    output_dir = rel2abs(OUTPUT_ROOT) / (datetime.datetime.now().strftime("%Y%m%d%H%M%S") + "_" + EXP_NAME)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Output dir:", output_dir)

    # --- Create positions ---
    config_sfe = ConfigFreqDomainSFE(
        freq=onp.linspace(100,500,32),
        snr=SNR_SFE,
        amplitude=1.0,
        rad_sct=RAD_SCT if USE_SCATTERING else 0.0,
        pos_sct=POS_SCT,
        pos_src=POS_SRC,
        num_err=NUM_ERR,
        rad_exclude=RAD_EXCLUDE if USE_SCATTERING else 0.0,
        error_region_type=ERROR_REGION_TYPE,
        target_region_type=TARGET_REGION_TYPE
    )
    pos = make_pos(config_sfe)
    plot_pos(pos, config_sfe, ConfigPlotPos(), output_dir / "positions.png", show=True)

    # --- Create plant IR ---
    plant_ir = onp.zeros((NUM_SPK, NUM_ERR, FILTER_LENGTH))
    for spk in range(NUM_SPK):
        for err in range(NUM_ERR):
            distance = onp.linalg.norm(pos.source[0] - pos.error[err])
            n_delay = int(round(distance / 343 * SAMPLERATE))
            if n_delay < FILTER_LENGTH:
                plant_ir[spk, err, n_delay] = 0.1

    # --- FxLMS configuration ---
    class Cfg: pass
    cfg = Cfg()
    cfg.num_update = NUM_UPDATE
    cfg.filter_length = FILTER_LENGTH
    cfg.num_err = NUM_ERR
    cfg.num_spk = NUM_SPK
    cfg.mu_init = MU
    cfg.noise_power = NOISE_POWER
    cfg.amplitude = REF_AMPLITUDE
    cfg.plant_ir = plant_ir

    pad_len = FILTER_LENGTH - 1
    ref_len = NUM_UPDATE + pad_len
    raw_ref = BandlimitedNoiseSource(REF_AMPLITUDE, [150,500], SAMPLERATE).getSamples(ref_len)[0]
    cfg.ref_signal = onp.concatenate([onp.zeros(pad_len), raw_ref])

    sim_time = SimulatorTimeDomainANCFxLMS(cfg)
    sim_time.run()
    results = sim_time.get_results()

    # --- Plot results ---
    plt.figure(figsize=(10,3))
    plt.plot(results["error_signal"].mean(axis=0))
    plt.title("Mean Error Signal (over microphones)")
    plt.xlabel("Sample")
    plt.ylabel("Error")
    plt.grid()
    plt.savefig(output_dir/"error_mean.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8,4))
    plt.plot(onp.abs(results["filter_weights"][0]))
    plt.title("Filter weights magnitude (speaker 0)")
    plt.xlabel("tap")
    plt.grid()
    plt.savefig(output_dir/"weights_spk0.png", dpi=150)
    plt.close()

    print("Pipeline completed. Results saved to:", output_dir)

if __name__ == "__main__":
    main()

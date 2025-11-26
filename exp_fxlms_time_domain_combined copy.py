#!/usr/bin/env python3
"""
Combined pipeline:
  SFE (optional) -> estimate frequency-domain transfer functions -> convert to
  time-domain impulse responses (plant_ir) -> run time-domain FxLMS simulation.

Uses make_pos(config) for point generation and plot_pos for visualization.
"""

import datetime
from pathlib import Path
import scipy.signal as spsig
import autograd.numpy as np
import numpy as onp
import matplotlib.pyplot as plt
from tqdm import tqdm

from ancsimulation.scatter.config import (
    ConfigFreqDomainSFE,
    ConfigMethodFreqDomainSFE,
    ConfigFreqDomainANC,
)
from ancsimulation.scatter.simulator import SimulatorFreqDomainSFE, SimulatorFreqDomainANC
from ancsimulation.scatter.simulator_time_domain import SimulatorTimeDomainANC
from ancsimulation.scatter.utilities import rel2abs
from ancsimulation.scatter.setup import make_pos
from ancsimulation.scatter.plot import plot_pos, ConfigPlotPos

# ---------------------------------------------------------------------
# User options
# ---------------------------------------------------------------------
USE_SCATTERING = False
OUTPUT_ROOT = Path("src/figures")
EXP_NAME = "combined_sfe_fxlms_full"
SAMPLERATE = 2000

# FxLMS parameters
FILTER_LENGTH = 64
NUM_UPDATE = 20000
MU = 1e-4
NOISE_POWER = 1e-8
REF_AMPLITUDE = 0.1

# Geometry & frequency
NUM_ERR = 32
NUM_SPK = 25
RAD_SCT = 0.3
POS_SCT = np.array([0.0, 0.0, 0.0])
POS_SRC = np.array([[2.0, 2.0, 0.0]])
POS_TGT = np.array([0.0, 0.0, 0.0])
RAD_EXCLUDE = 0.3
ERROR_REGION_TYPE = "sphere"
TARGET_REGION_TYPE = "sphere"
SNR_SFE = 40
SNR_ANC = 40

# ---------------------------------------------------------------------
# Band-limited noise source
# ---------------------------------------------------------------------
class BandlimitedNoiseSource:
    def __init__(self, amplitude, freqLim, samplerate):
        assert len(freqLim) == 2 and freqLim[0] < freqLim[1]
        self.amplitude = amplitude
        self.rng = onp.random.RandomState(1)
        wp = [freq for freq in freqLim]
        self.filtCoef = spsig.butter(4, wp, btype="bandpass", output="sos", fs=samplerate)
        testSig = spsig.sosfilt(self.filtCoef, self.rng.normal(size=10000))
        testSigPow = onp.mean(testSig**2)
        self.normFactor = onp.sqrt(0.5) / onp.sqrt(testSigPow)
        self.zi = spsig.sosfilt_zi(self.filtCoef)

    def getSamples(self, numSamples):
        noise = self.rng.normal(size=numSamples) * self.amplitude
        filtNoise, self.zi = spsig.sosfilt(self.filtCoef, noise, zi=self.zi)
        filtNoise *= self.normFactor
        return filtNoise[None, :]

# ---------------------------------------------------------------------
# FxLMS time-domain simulator
# ---------------------------------------------------------------------
class SimulatorTimeDomainANCFxLMS(SimulatorTimeDomainANC):
    def __init__(self, config):
        try:
            super().__init__(config)
        except Exception:
            self.num_update = config.num_update
            self.filter_length = config.filter_length
            self.num_err = config.num_err
            self.num_spk = config.num_spk
            self.mu_init = config.mu_init
            self.noise_power = config.noise_power
            self.amplitude = config.amplitude
            self.W = np.zeros((self.num_spk, self.filter_length))
            self.x_buffer = np.zeros((self.num_spk, self.filter_length))
            self.ref_signal = np.zeros(self.num_update + self.filter_length)
            self.plant_ir = np.zeros((self.num_spk, self.num_err, self.filter_length))
            self.error_signal = np.zeros((self.num_err, self.num_update))
            self.spk_output = np.zeros((self.num_spk, self.num_update))

        if hasattr(config, "plant_ir"):
            pir = np.asarray(config.plant_ir)
            if pir.shape != (self.num_spk, self.num_err, self.filter_length):
                raise ValueError(f"plant_ir shape must be {(self.num_spk, self.num_err, self.filter_length)}, got {pir.shape}")
            self.plant_ir = pir
        if hasattr(config, "ref_signal"):
            rs = np.asarray(config.ref_signal)
            if rs.shape[0] < (self.num_update + self.filter_length):
                raise ValueError("ref_signal too short for simulation")
            self.ref_signal = rs

    def run(self):
        print("Starting FxLMS simulation...")
        for n in tqdm(range(self.num_update)):
            current_sample = float(self.ref_signal[n + self.filter_length - 1])
            for spk in range(self.num_spk):
                self.x_buffer[spk, 1:] = self.x_buffer[spk, :-1]
                self.x_buffer[spk, 0] = current_sample

            for spk in range(self.num_spk):
                self.spk_output[spk, n] = float(np.dot(self.W[spk], self.x_buffer[spk]))

            y_err = np.zeros(self.num_err)
            for err in range(self.num_err):
                conv_sum = 0.0
                for spk in range(self.num_spk):
                    x_seg = self.spk_output[spk, max(0, n - self.filter_length + 1): n + 1][::-1]
                    if len(x_seg) < self.filter_length:
                        x_seg = np.concatenate((x_seg, np.zeros(self.filter_length - len(x_seg))))
                    conv_sum += float(np.sum(self.plant_ir[spk, err, :] * x_seg))
                y_err[err] = conv_sum

            noise = onp.random.normal(0, onp.sqrt(self.noise_power), size=self.num_err)
            e = -y_err + noise
            self.error_signal[:, n] = e

            for spk in range(self.num_spk):
                PIR = self.plant_ir[spk, :, :]
                gradient = e @ PIR
                self.W[spk, :] += 2.0 * self.mu_init * gradient
        print("FxLMS simulation completed.")

    def get_results(self):
        return {"error_signal": self.error_signal, "filter_weights": self.W}

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def freq_responses_to_ir(Hf, freqs, filter_length):
    Nfreq, num_err, num_spk = Hf.shape
    Nfft = max(2**int(onp.ceil(onp.log2(filter_length*2))), Nfreq*2)
    plant_ir = onp.zeros((num_spk, num_err, filter_length))
    for spk in range(num_spk):
        for err in range(num_err):
            h_pos = onp.zeros(Nfft, dtype=onp.complex128)
            n_place = min(Nfreq, Nfft//2)
            h_pos[1:n_place+1] = Hf[:n_place, err, spk]
            h_pos[-n_place:] = onp.conj(h_pos[1:n_place+1])[::-1]
            h_time = onp.fft.ifft(h_pos)
            plant_ir[spk, err, :] = onp.real(h_time[:filter_length])
    max_abs = onp.max(onp.abs(plant_ir))
    if max_abs > 0:
        plant_ir = plant_ir / (max_abs + 1e-12) * 0.1
    return plant_ir

def extract_H_from_sim_anc(sim_anc):
    candidates = []
    for name in dir(sim_anc):
        if "trans" in name.lower() or "h" == name.lower():
            try: candidates.append(getattr(sim_anc, name))
            except: pass
    for obj in candidates:
        arr = onp.array(obj)
        if arr.ndim == 3 and onp.iscomplexobj(arr): return arr
    return None

# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def main():
    # Create output directory early
    output_dir = rel2abs(OUTPUT_ROOT) / (datetime.datetime.now().strftime("%Y%m%d%H%M%S") + "_" + EXP_NAME)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Output dir:", output_dir)

    # ---------------------------------------------
    # Run SFE (optional)
    # ---------------------------------------------
    noise_src = BandlimitedNoiseSource(amplitude=1.0, freqLim=[150,500], samplerate=SAMPLERATE)
    sample_length = 66
    time_samples = noise_src.getSamples(sample_length)[0]
    fft_noise = onp.fft.fft(time_samples)
    freqs_fft = onp.fft.fftfreq(sample_length, 1/SAMPLERATE)
    SFE_FREQ = freqs_fft[freqs_fft>0]
    print("SFE_FREQ:", SFE_FREQ)

    if USE_SCATTERING:
        config_sfe = ConfigFreqDomainSFE(
            freq=SFE_FREQ,
            snr=SNR_SFE,
            amplitude=10.0/np.sqrt(2)+10.0/np.sqrt(2)*1j,
            rad_sct=RAD_SCT if RAD_SCT>0 else 1e-6,
            pos_sct=POS_SCT,
            pos_src=POS_SRC,
            num_err=NUM_ERR,
            rad_exclude=RAD_EXCLUDE if RAD_EXCLUDE>0 else 1e-6,
            error_region_type=ERROR_REGION_TYPE,
            target_region_type=TARGET_REGION_TYPE
        )
        sim_sfe = SimulatorFreqDomainSFE(config_sfe)
        config_method = ConfigMethodFreqDomainSFE(
            algo="KI",
            lambda1_array=onp.array([1e-2]),
            rho_array=onp.array([[0,0,0]]),
            ki_signal="all",
            label="KRR",
            color="gray",
            ls="dotted",
            marker="",
            force_run=False
        )
        sim_sfe.prepare([config_method])
        sim_sfe.run()
        # plot 3D all points before creating simulator
        pos = make_pos(config_sfe)
        # Always plot pos regardless of USE_SCATTERING
        plot_pos(pos, config_sfe, ConfigPlotPos(), output_dir / "pos_before_simulation_sfe.png", show=True)
        plt.show()

    else:
        # If not using scattering, still create pos variable with appropriate config to plot
        # Use ANC config to create pos for non-scattering mode
        # This block added to ensure pos is plotted always
        config_sfe_dummy = ConfigFreqDomainSFE(
            freq=SFE_FREQ,
            snr=SNR_SFE,
            amplitude=10.0/np.sqrt(2)+10.0/np.sqrt(2)*1j,
            rad_sct=0.0,
            pos_sct=np.array([0.0, 0.0, 0.0]),
            pos_src=POS_SRC,
            num_err=NUM_ERR,
            rad_exclude=0.0,
            error_region_type=ERROR_REGION_TYPE,
            target_region_type=TARGET_REGION_TYPE
        )
        pos = make_pos(config_sfe_dummy)
        plot_pos(pos, config_sfe_dummy, ConfigPlotPos(), output_dir / "pos_before_simulation_sfe_dummy.png", show=True)
        plt.show()

    # ---------------------------------------------
    # ANC freq-domain configuration
    # ---------------------------------------------
    config_anc = ConfigFreqDomainANC(
        freq=SFE_FREQ,
        snr=SNR_ANC,
        amplitude=10.0/np.sqrt(2)+10.0/np.sqrt(2)*1j,
        rad_sct=RAD_SCT if USE_SCATTERING else 0.0,
        pos_sct=POS_SCT,
        pos_src=POS_SRC,
        pos_tgt=POS_TGT,
        num_err=NUM_ERR,
        num_spk=NUM_SPK,
        rad_spk=[1.0],
        rad_exclude=RAD_EXCLUDE if USE_SCATTERING else 0.0,
        error_region_type=ERROR_REGION_TYPE,
        target_region_type=TARGET_REGION_TYPE,
        speaker_region_type="sphere"
    )
    sim_anc = SimulatorFreqDomainANC(config_anc)

    # plot positions including speakers
    pos_anc = make_pos(config_anc)
    plot_pos(pos_anc, config_anc, ConfigPlotPos(), output_dir / "pos_anc_before_simulation.png", show=True)

    # ---------------------------------------------
    # Extract Hf and convert to plant IR
    # ---------------------------------------------
    # Hf = extract_H_from_sim_anc(sim_anc)
    # if Hf is None:
    #     Nfreq = len(SFE_FREQ)
    #     Hf = onp.zeros((Nfreq, NUM_ERR, NUM_SPK), dtype=onp.complex128)
    #     for fi in range(Nfreq):
    #         phase = onp.exp(-1j*2*onp.pi*SFE_FREQ[fi]/1000)
    #         amp = 0.01*onp.ones((NUM_ERR, NUM_SPK))
    #         Hf[fi,:,:] = amp*phase*(0.5+0.5*onp.random.rand(NUM_ERR, NUM_SPK))
    # plant_ir = freq_responses_to_ir(Hf, SFE_FREQ, FILTER_LENGTH)
    
    if USE_SCATTERING:
        # Ambil Hf dari simulator freq-domain ANC
        Hf = extract_H_from_sim_anc(sim_anc)
        if Hf is None:
            Nfreq = len(SFE_FREQ)
            Hf = onp.zeros((Nfreq, NUM_ERR, NUM_SPK), dtype=onp.complex128)
            for fi in range(Nfreq):
                phase = onp.exp(-1j*2*onp.pi*SFE_FREQ[fi]/1000)
                amp = 0.01*onp.ones((NUM_ERR, NUM_SPK))
                Hf[fi,:,:] = amp*phase*(0.5+0.5*onp.random.rand(NUM_ERR, NUM_SPK))
        plant_ir = freq_responses_to_ir(Hf, SFE_FREQ, FILTER_LENGTH)

    else:
        # USE_SCATTERING=False → buat IR direct path berdasarkan jarak
        plant_ir = onp.zeros((NUM_SPK, NUM_ERR, FILTER_LENGTH))
        for spk in range(NUM_SPK):
            for err in range(NUM_ERR):
                distance = onp.linalg.norm(POS_SRC[spk] - POS_TGT if POS_TGT is not None else POS_SRC[spk])
                n_delay = int(round(distance / 343 * SAMPLERATE))  # 343 m/s = kecepatan suara
                if n_delay < FILTER_LENGTH:
                    plant_ir[spk, err, n_delay] = 0.1  # gain IR


    # ---------------------------------------------
    # FxLMS time-domain simulation
    # ---------------------------------------------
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
    ref_len = NUM_UPDATE + FILTER_LENGTH
    cfg.ref_signal = BandlimitedNoiseSource(REF_AMPLITUDE, [150,500], SAMPLERATE).getSamples(ref_len)[0]

    sim_time = SimulatorTimeDomainANCFxLMS(cfg)
    sim_time.run()
    results = sim_time.get_results()

    # Compute primary error signal from source to error mics
    Hf_primary = sim_anc.trans_inc.error  # (nfreq, num_err, num_src)
    primary_ir = freq_responses_to_ir(Hf_primary, SFE_FREQ, FILTER_LENGTH)  # (num_src, num_err, filter_length)
    primary_error_signal = np.zeros((NUM_ERR, NUM_UPDATE))
    for err in range(NUM_ERR):
        # Assume num_src=1, take first source
        conv_result = spsig.convolve(cfg.ref_signal, primary_ir[0, err, :], mode='valid')
        primary_error_signal[err, :] = conv_result[:NUM_UPDATE]

    # Compute per-iteration powers (mean over mics) and reduction
    primary_power = np.mean(primary_error_signal**2, axis=0)
    error_power = np.mean(results["error_signal"]**2, axis=0)
    reduction_db = 10 * np.log10(primary_power / (error_power + 1e-12))

    # ---------------------------------------------
    # Save plots
    # ---------------------------------------------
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

    # Plot noise reduction
    fig, axs = plt.subplots(2, 1, figsize=(12, 8))

    axs[0].semilogy(primary_power, label='Primary Power', alpha=0.7)
    axs[0].semilogy(error_power, label='Error Power', alpha=0.7)
    axs[0].set_title("Power Signals (mean over mics)")
    axs[0].set_xlabel("Iteration")
    axs[0].set_ylabel("Power")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(reduction_db)
    axs[1].set_title("Noise Reduction (dB)")
    axs[1].set_xlabel("Iteration")
    axs[1].set_ylabel("Reduction (dB)")
    axs[1].grid(True)

    plt.tight_layout()
    plt.savefig(output_dir / "noise_reduction.png", dpi=150)
    plt.close()

    print("Pipeline completed. Results saved to:", output_dir)


if __name__ == "__main__":
    main()

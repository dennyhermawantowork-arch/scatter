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
import itertools

from ancsimulation.scatter.config import (
    ConfigFreqDomainSFE,
    ConfigMethodFreqDomainSFE,
    ConfigFreqDomainANC,
)
from ancsimulation.scatter.simulator import SimulatorFreqDomainSFE, SimulatorFreqDomainANC
from ancsimulation.scatter.simulator_time_domain import SimulatorTimeDomainANC
from ancsimulation.scatter.utilities import rel2abs
from ancsimulation.scatter.setup import make_pos
from ancsimulation.scatter.plot import plot_pos, ConfigPlotPos, plot_dist
from ancsimulation.scatter.ki import kernel, compose_kernel_function, calc_nmse, Result
import ancsimulation.scatter.ki as ki_module

# ---------------------------------------------------------------------
# User options
# ---------------------------------------------------------------------
USE_SCATTERING = False  # Will run both True and False in comparison mode
OUTPUT_ROOT = Path("src/figures")
EXP_NAME = "combined_sfe_fxlms_comparison"
SAMPLERATE = 2000
RUN_COMPARISON = True  # Set to True to run both scattering=True and False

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
        # Pre-compute primary noise signal (from source to error mics) if available
        primary_noise_signal = None
        if hasattr(self, 'primary_ir') and self.primary_ir is not None:
            primary_noise_signal = onp.zeros((self.num_err, self.num_update))
            for err in range(self.num_err):
                # Convolve reference signal with primary IR
                conv_result = spsig.convolve(self.ref_signal, self.primary_ir[0, err, :], mode='valid')
                primary_noise_signal[err, :] = conv_result[:self.num_update]
        
        for n in tqdm(range(self.num_update)):
            current_sample = float(self.ref_signal[n + self.filter_length - 1])
            for spk in range(self.num_spk):
                self.x_buffer[spk, 1:] = self.x_buffer[spk, :-1]
                self.x_buffer[spk, 0] = current_sample

            # Compute speaker output: y = W * x (filter applied to reference signal)
            for spk in range(self.num_spk):
                self.spk_output[spk, n] = float(np.dot(self.W[spk], self.x_buffer[spk]))

            # Compute secondary signal at error mics: y_err = sum_over_spk(plant_ir * spk_output)
            y_err = np.zeros(self.num_err)
            for err in range(self.num_err):
                conv_sum = 0.0
                for spk in range(self.num_spk):
                    # Convolve speaker output with plant IR
                    x_seg = self.spk_output[spk, max(0, n - self.filter_length + 1): n + 1][::-1]
                    if len(x_seg) < self.filter_length:
                        x_seg = np.concatenate((x_seg, np.zeros(self.filter_length - len(x_seg))))
                    conv_sum += float(np.sum(self.plant_ir[spk, err, :] * x_seg))
                y_err[err] = conv_sum

            # Error signal = primary noise + secondary signal + sensor noise
            # Following ANC: e = d + G*y + n, where d is primary, G*y is secondary
            noise = onp.random.normal(0, onp.sqrt(self.noise_power), size=self.num_err)
            if primary_noise_signal is not None:
                # e = primary + secondary + noise
                e = primary_noise_signal[:, n] + y_err + noise
            else:
                # If primary IR not available, assume primary is zero (for testing)
                # In real ANC, primary should always be included
                e = y_err + noise
            self.error_signal[:, n] = e

            # FxLMS update: W(n+1) = W(n) - 2*mu*sum_over_err(e[err]*x_filtered[err])
            # where x_filtered[err] is reference signal filtered through plant model from speaker to error mic
            for spk in range(self.num_spk):
                # For each error mic, compute filtered reference signal through plant model
                # x_filtered[err] = x_buffer filtered by plant_ir[spk, err]
                gradient = onp.zeros(self.filter_length)
                for err in range(self.num_err):
                    # Filter x_buffer through plant IR from speaker to error mic
                    x_filtered_err = onp.convolve(self.x_buffer[spk, :], self.plant_ir[spk, err, :], mode='valid')
                    # Pad or truncate to filter_length
                    if len(x_filtered_err) < self.filter_length:
                        x_filtered_err = onp.pad(x_filtered_err, (0, self.filter_length - len(x_filtered_err)))
                    elif len(x_filtered_err) > self.filter_length:
                        x_filtered_err = x_filtered_err[:self.filter_length]
                    # Accumulate gradient: e[err] * x_filtered[err]
                    gradient += e[err] * x_filtered_err
                
                # Update filter weights: W = W - 2*mu*gradient
                self.W[spk, :] -= 2.0 * self.mu_init * gradient
        print("FxLMS simulation completed.")

    def get_results(self):
        return {
            "error_signal": self.error_signal, 
            "filter_weights": self.W,
            "spk_output": self.spk_output
        }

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

def plot_pos_with_observation(pos, config, output_path, show=False):
    """Plot 3D positions including observation points"""
    config_plot = ConfigPlotPos()
    fig = plt.figure(figsize=config_plot.figsize)
    ax = fig.add_subplot(projection="3d")
    
    # Plot source
    ax.scatter(pos.source[:, 0], pos.source[:, 1], pos.source[:, 2], marker="*", color="blue", s=100, label="Source")
    
    # Plot scatterer sphere if rad_sct > 0
    if config.rad_sct > 0:
        u = onp.linspace(0, 2 * onp.pi, 50)
        v = onp.linspace(0, onp.pi, 50)
        x = config.rad_sct * onp.outer(onp.cos(u), onp.sin(v)) + config.pos_sct[0]
        y = config.rad_sct * onp.outer(onp.sin(u), onp.sin(v)) + config.pos_sct[1]
        z = config.rad_sct * onp.outer(onp.ones(onp.size(u)), onp.cos(v)) + config.pos_sct[2]
        ax.plot_surface(x, y, z, color="gray", alpha=0.3, antialiased=True)
    
    # Plot target region sphere
    u = onp.linspace(0, 2 * onp.pi, 50)
    v = onp.linspace(0, onp.pi, 50)
    x = config.dims_tgt[0] / 2 * onp.outer(onp.cos(u), onp.sin(v))
    y = config.dims_tgt[0] / 2 * onp.outer(onp.sin(u), onp.sin(v))
    z = config.dims_tgt[0] / 2 * onp.outer(onp.ones(onp.size(u)), onp.cos(v))
    ax.plot_surface(x, y, z, color="yellow", alpha=0.1, antialiased=True)
    
    # Plot error microphones
    ax.scatter(pos.error[:, 0], pos.error[:, 1], pos.error[:, 2], marker="x", color="red", s=50, label="Error mics")
    
    # Plot speakers if available
    if len(pos.speaker) > 0:
        ax.scatter(pos.speaker[:, 0], pos.speaker[:, 1], pos.speaker[:, 2], marker="o", color="green", s=50, label="Speakers")
    
    # Plot observation points
    if len(pos.observation) > 0:
        ax.scatter(pos.observation[:, 0], pos.observation[:, 1], pos.observation[:, 2], 
                  marker=".", color="cyan", s=10, alpha=0.5, label="Observation points")
    
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    ax.set_zlim3d(-1, 1)
    ax.set_box_aspect((xmax - xmin, ymax - ymin, 2))
    ax.set_xlabel("x (m)", fontsize=config_plot.fontsize)
    ax.set_ylabel("y (m)", fontsize=config_plot.fontsize)
    ax.set_zlabel("z (m)", fontsize=config_plot.fontsize)
    ax.set_zticks(onp.arange(-1, 1.1, 0.5))
    ax.tick_params(labelsize=config_plot.fontsize)
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.subplots_adjust(left=0.00, right=0.85, top=1.0, bottom=0.05)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)

# ---------------------------------------------------------------------
# Run single simulation
# ---------------------------------------------------------------------
def run_single_simulation(use_scattering, output_dir, SFE_FREQ):
    """
    Run a single simulation with specified scattering mode.
    Returns dictionary with results for comparison.
    """
    print(f"\n{'='*60}")
    print(f"Running simulation with USE_SCATTERING={use_scattering}")
    print(f"{'='*60}\n")
    
    # ---------------------------------------------
    # Run SFE (only if scattering=True)
    # ---------------------------------------------
    if use_scattering:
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
        # Try loading saved session for the same configuration to avoid recomputing
        import pathlib
        import hashlib
        saved_session_base_dir = pathlib.Path("src/savedsessions/freqdomainsfe")

        # Replaced saved session loading with direct SFE run to simplify per user request (skip hashing/loaded session)
        sim_sfe.prepare([config_method])
        sim_sfe.run()
        pos = make_pos(config_sfe)
        plot_pos(pos, config_sfe, ConfigPlotPos(), 
                output_dir / f"pos_sfe_scattering_{use_scattering}.png", show=False)
        plot_pos_with_observation(pos, config_sfe, 
                output_dir / f"pos_sfe_with_obs_scattering_{use_scattering}.png", show=False)

    # ---------------------------------------------
    # ANC freq-domain configuration
    # ---------------------------------------------
    config_anc = ConfigFreqDomainANC(
        freq=SFE_FREQ,
        snr=SNR_ANC,
        amplitude=10.0/np.sqrt(2)+10.0/np.sqrt(2)*1j,
        rad_sct=RAD_SCT if use_scattering else 0.0,
        pos_sct=POS_SCT,
        pos_src=POS_SRC,
        pos_tgt=POS_TGT,
        num_err=NUM_ERR,
        num_spk=NUM_SPK,
        rad_spk=[1.0],
        rad_exclude=RAD_EXCLUDE if use_scattering else 0.0,
        error_region_type=ERROR_REGION_TYPE,
        target_region_type=TARGET_REGION_TYPE,
        speaker_region_type="sphere"
    )
    sim_anc = SimulatorFreqDomainANC(config_anc)
    pos_anc = make_pos(config_anc)
    plot_pos(pos_anc, config_anc, ConfigPlotPos(), 
            output_dir / f"pos_anc_scattering_{use_scattering}.png", show=False)
    plot_pos_with_observation(pos_anc, config_anc, 
            output_dir / f"pos_anc_with_obs_scattering_{use_scattering}.png", show=False)

    # ---------------------------------------------
    # Extract Hf and convert to plant IR
    # ---------------------------------------------
    if use_scattering:
        Hf_plant = sim_anc.trans_inc_spk.error + sim_anc.trans_sct_spk.error
        plant_ir = freq_responses_to_ir(Hf_plant, SFE_FREQ, FILTER_LENGTH)
    else:
        pos_spk = pos_anc.speaker
        pos_err = pos_anc.error
        plant_ir = onp.zeros((NUM_SPK, NUM_ERR, FILTER_LENGTH))
        for spk in range(NUM_SPK):
            for err in range(NUM_ERR):
                distance = onp.linalg.norm(pos_spk[spk] - pos_err[err])
                n_delay = int(round(distance / 343 * SAMPLERATE))
                if n_delay < FILTER_LENGTH:
                    plant_ir[spk, err, n_delay] = 0.1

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
    
    # Pre-compute primary IR
    if use_scattering:
        Hf_primary = sim_anc.trans_inc.error + sim_anc.trans_sct.error
        primary_ir = freq_responses_to_ir(Hf_primary, SFE_FREQ, FILTER_LENGTH)
    else:
        pos_src = pos_anc.source
        pos_err = pos_anc.error
        num_src = pos_src.shape[0]
        primary_ir = onp.zeros((num_src, NUM_ERR, FILTER_LENGTH))
        for src in range(num_src):
            for err in range(NUM_ERR):
                distance = onp.linalg.norm(pos_src[src] - pos_err[err])
                n_delay = int(round(distance / 343 * SAMPLERATE))
                if n_delay < FILTER_LENGTH:
                    primary_ir[src, err, n_delay] = 0.1
    
    sim_time = SimulatorTimeDomainANCFxLMS(cfg)
    sim_time.primary_ir = primary_ir
    sim_time.run()
    results = sim_time.get_results()

    # ---------------------------------------------
    # ANC evaluation at observation points
    # ---------------------------------------------
    print(f"Computing ANC evaluation at observation points (scattering={use_scattering})...")
    
    pos_obs = pos_anc.observation
    num_obs = len(pos_obs)
    Nfreq = len(SFE_FREQ)
    
    trans_primary_obs = sim_anc.trans_inc.observation + sim_anc.trans_sct.observation
    dist_obs_primary = (trans_primary_obs @ sim_anc.s[:, :, None])[:, :, 0]
    
    Nfft = max(2**int(onp.ceil(onp.log2(FILTER_LENGTH*2))), Nfreq*2)
    trans_spk2obs = sim_anc.trans_inc_spk.observation + sim_anc.trans_sct_spk.observation
    
    num_src = sim_anc.s.shape[1]
    
    # Convert converged filter weights to frequency domain
    filt_converged_freq = onp.zeros((Nfreq, NUM_SPK, num_src), dtype=onp.complex128)
    for spk in range(NUM_SPK):
        w_freq = onp.fft.fft(results["filter_weights"][spk], n=Nfft)
        for fi, freq in enumerate(SFE_FREQ):
            bin_idx = int(round(freq * Nfft / SAMPLERATE))
            if bin_idx < Nfft // 2:
                for src in range(num_src):
                    filt_converged_freq[fi, spk, src] = w_freq[bin_idx]
    
    # Calculate secondary sound field
    dist_obs_secondary = onp.zeros((Nfreq, num_obs, num_src), dtype=onp.complex128)
    for fi in range(Nfreq):
        dist_obs_secondary[fi, :, :] = trans_spk2obs[fi, :, :] @ filt_converged_freq[fi, :, :] @ sim_anc.s[fi, :, None]
    
    dist_obs_primary_expanded = dist_obs_primary[:, :, None]
    dist_obs_total = dist_obs_primary_expanded + dist_obs_secondary
    
    # Noise reduction
    nr_obs = 20 * onp.log10(
        onp.abs(dist_obs_total[:, :, 0]) / (onp.abs(dist_obs_primary) + 1e-12)
    )
    nr_obs_mean = onp.mean(nr_obs, axis=1)
    
    # Compute error signal metrics
    primary_error_signal = np.zeros((NUM_ERR, NUM_UPDATE))
    for err in range(NUM_ERR):
        conv_result = spsig.convolve(cfg.ref_signal, primary_ir[0, err, :], mode='valid')
        primary_error_signal[err, :] = conv_result[:NUM_UPDATE]
    
    primary_power = np.mean(primary_error_signal**2, axis=0)
    error_power = np.mean(results["error_signal"]**2, axis=0)
    reduction_db = 10 * np.log10(primary_power / (error_power + 1e-12))
    
    return {
        'use_scattering': use_scattering,
        'SFE_FREQ': SFE_FREQ,
        'nr_obs_mean': nr_obs_mean,
        'nr_obs': nr_obs,
        'dist_obs_total': dist_obs_total,
        'pos_anc': pos_anc,
        'config_anc': config_anc,
        'results': results,
        'reduction_db': reduction_db,
        'primary_power': primary_power,
        'error_power': error_power,
    }

# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def main():
    # Create output directory early
    output_dir = rel2abs(OUTPUT_ROOT) / (datetime.datetime.now().strftime("%Y%m%d%H%M%S") + "_" + EXP_NAME)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Output dir:", output_dir)

    # ---------------------------------------------
    # Generate frequency components
    # ---------------------------------------------
    noise_src = BandlimitedNoiseSource(amplitude=1.0, freqLim=[150,500], samplerate=SAMPLERATE)
    sample_length = 66
    time_samples = noise_src.getSamples(sample_length)[0]
    fft_noise = onp.fft.fft(time_samples)
    freqs_fft = onp.fft.fftfreq(sample_length, 1/SAMPLERATE)
    SFE_FREQ = freqs_fft[freqs_fft>0]
    print("SFE_FREQ:", SFE_FREQ)

    # ---------------------------------------------
    # Run simulations for comparison
    # ---------------------------------------------
    if RUN_COMPARISON:
        # Run both scattering=True and scattering=False
        results_scattering_true = run_single_simulation(True, output_dir, SFE_FREQ)
        results_scattering_false = run_single_simulation(False, output_dir, SFE_FREQ)
        
        # ---------------------------------------------
        # Comparison plots
        # ---------------------------------------------
        print("\nGenerating comparison plots...")
        
        # Plot 1: Noise reduction vs frequency comparison
        plt.figure(figsize=(12, 6))
        plt.plot(results_scattering_true['SFE_FREQ'], results_scattering_true['nr_obs_mean'], 
                'b-', linewidth=2, marker='o', markersize=4, label='With Scattering (SFE)')
        plt.plot(results_scattering_false['SFE_FREQ'], results_scattering_false['nr_obs_mean'], 
                'r--', linewidth=2, marker='s', markersize=4, label='Without Scattering (Direct Path)')
        plt.xlabel('Frequency (Hz)', fontsize=12)
        plt.ylabel('Noise Reduction (dB)', fontsize=12)
        plt.title('ANC Performance Comparison at Observation Points', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(output_dir / "comparison_nr_observation_points.png", dpi=150)
        plt.close()
        
        # Plot 2: Noise reduction convergence comparison
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(results_scattering_true['reduction_db'], 'b-', linewidth=1.5, alpha=0.7, 
               label='With Scattering (SFE)')
        ax.plot(results_scattering_false['reduction_db'], 'r--', linewidth=1.5, alpha=0.7, 
               label='Without Scattering (Direct Path)')
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('Noise Reduction at Error Mics (dB)', fontsize=12)
        ax.set_title('ANC Convergence Comparison (Error Microphones)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(output_dir / "comparison_convergence_error_mics.png", dpi=150)
        plt.close()
        
        # Plot 3: Power signals comparison
        fig, axs = plt.subplots(2, 1, figsize=(12, 8))
        
        # With scattering
        axs[0].semilogy(results_scattering_true['primary_power'], 'b-', alpha=0.5, label='Primary Power')
        axs[0].semilogy(results_scattering_true['error_power'], 'b--', alpha=0.7, label='Error Power')
        axs[0].set_title('With Scattering (SFE)', fontsize=12, fontweight='bold')
        axs[0].set_xlabel('Iteration')
        axs[0].set_ylabel('Power')
        axs[0].legend()
        axs[0].grid(True, alpha=0.3)
        
        # Without scattering
        axs[1].semilogy(results_scattering_false['primary_power'], 'r-', alpha=0.5, label='Primary Power')
        axs[1].semilogy(results_scattering_false['error_power'], 'r--', alpha=0.7, label='Error Power')
        axs[1].set_title('Without Scattering (Direct Path)', fontsize=12, fontweight='bold')
        axs[1].set_xlabel('Iteration')
        axs[1].set_ylabel('Power')
        axs[1].legend()
        axs[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / "comparison_power_signals.png", dpi=150)
        plt.close()
        
        # Plot 4: Spatial distribution comparison for selected frequencies
        freq_plot_indices = [i for i, f in enumerate(SFE_FREQ) if f in [200, 300, 400, 500]]
        if freq_plot_indices:
            for fi in freq_plot_indices:
                freq_val = SFE_FREQ[fi]
                
                # Plot noise reduction distribution comparison
                try:
                    # With scattering
                    # nr_obs shape: (nfreq, num_obs), need (nfreq, num_obs, num_src) for plot_dist
                    nr_plot_true = results_scattering_true['nr_obs'][:, :, None]  # (nfreq, num_obs, 1)
                    plot_dist(
                        output_dir / f"nr_obs_scattering_TRUE_{freq_val:.0f}Hz.pdf",
                        results_scattering_true['pos_anc'],
                        results_scattering_true['config_anc'],
                        nr_plot_true,
                        fi,
                        color="pink",
                        vmin=-30,
                        vmax=0,
                        clabel="Noise Reduction (dB) - With Scattering",
                        plot_sct_flag=True,
                    )
                    
                    # Without scattering
                    nr_plot_false = results_scattering_false['nr_obs'][:, :, None]  # (nfreq, num_obs, 1)
                    plot_dist(
                        output_dir / f"nr_obs_scattering_FALSE_{freq_val:.0f}Hz.pdf",
                        results_scattering_false['pos_anc'],
                        results_scattering_false['config_anc'],
                        nr_plot_false,
                        fi,
                        color="pink",
                        vmin=-30,
                        vmax=0,
                        clabel="Noise Reduction (dB) - Without Scattering",
                        plot_sct_flag=True,
                    )
                except Exception as e:
                    print(f"Warning: Could not plot NR distribution for {freq_val}Hz: {e}")
        
        # Summary statistics
        print("\n" + "="*60)
        print("COMPARISON SUMMARY")
        print("="*60)
        print(f"\nAverage Noise Reduction at Observation Points:")
        print(f"  With Scattering:    {onp.mean(results_scattering_true['nr_obs_mean']):.2f} dB")
        print(f"  Without Scattering: {onp.mean(results_scattering_false['nr_obs_mean']):.2f} dB")
        print(f"\nFinal Noise Reduction at Error Mics:")
        print(f"  With Scattering:    {results_scattering_true['reduction_db'][-1]:.2f} dB")
        print(f"  Without Scattering: {results_scattering_false['reduction_db'][-1]:.2f} dB")
        print("="*60 + "\n")
        
        print("Comparison plots saved to:", output_dir)
        return
    
    # Original single simulation mode (if RUN_COMPARISON=False)
    # This keeps the original functionality for backward compatibility
    if USE_SCATTERING:
        # Process flow when USE_SCATTERING=True:
        # 1. Generate bandlimited noise ✓ (above)
        # 2. Convert to frequency domain ✓ (above)
        # 3. Process per frequency using SFE (below)
        # 4. After SFE, transfer functions are composed from frequency components
        # 5. Transfer functions are converted to impulse responses
        # 6. Impulse responses are used for ANC simulation and FxLMS filter updates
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
        # Also plot with observation points
        plot_pos_with_observation(pos, config_sfe, output_dir / "pos_sfe_with_obs_before_simulation.png", show=True)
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

        # Load saved session if exists to avoid recomputation (like scattering=True)
        import pathlib
        import hashlib
        saved_session_base_dir = pathlib.Path("src/savedsessions/freqdomainsfe")

        def config_hash(config):
            key_str = f"{config.freq.tostring()}_{config.snr}_{config.amplitude}_{config.rad_sct.tostring()}_{config.pos_sct.tostring()}_{config.pos_src.tostring()}_{config.num_err}_{config.rad_exclude}_{config.error_region_type}_{config.target_region_type}"
            return hashlib.md5(key_str.encode()).hexdigest()

        unique_hash = config_hash(config_sfe_dummy)
        saved_session_dir_dummy = saved_session_base_dir / f"{unique_hash}_{pos.session_dir_path.name}"

        session_exists_dummy = saved_session_dir_dummy.exists() and any(saved_session_dir_dummy.iterdir())
        if session_exists_dummy:
            print(f"Loading saved SFE session data from {saved_session_dir_dummy} to avoid recomputation.")
            pos.session.load_session(saved_session_dir_dummy)
        else:
            print("No saved session found for scattering=False mode. Proceeding without loading.")

        plot_pos(pos, config_sfe_dummy, ConfigPlotPos(), output_dir / "pos_before_simulation_sfe_dummy.png", show=True)
        # Also plot with observation points
        plot_pos_with_observation(pos, config_sfe_dummy, output_dir / "pos_sfe_dummy_with_obs_before_simulation.png", show=True)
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

    # plot positions including speakers and observation points
    pos_anc = make_pos(config_anc)
    plot_pos(pos_anc, config_anc, ConfigPlotPos(), output_dir / "pos_anc_before_simulation.png", show=True)
    # Also plot with observation points highlighted
    plot_pos_with_observation(pos_anc, config_anc, output_dir / "pos_anc_with_obs_before_simulation.png", show=True)

    # ---------------------------------------------
    # Extract Hf and convert to plant IR
    # Plant IR: transfer function from speakers to error microphones
    # This is the "plant model" used in FxLMS algorithm
    # ---------------------------------------------
    if USE_SCATTERING:
        # Plant IR: transfer function from speakers to error mics
        # Following ANC: plant = trans_inc_spk.error + trans_sct_spk.error
        # Shape: (nfreq, num_err, num_spk) -> (num_spk, num_err, filter_length)
        Hf_plant = sim_anc.trans_inc_spk.error + sim_anc.trans_sct_spk.error  # (nfreq, num_err, num_spk)
        plant_ir = freq_responses_to_ir(Hf_plant, SFE_FREQ, FILTER_LENGTH)  # (num_spk, num_err, filter_length)
    else:
        # Process flow when USE_SCATTERING=False:
        # Generate impulse responses directly from distance (no frequency-domain processing)
        # 1. Source to error microphone: calculated below as primary_ir
        # 2. Source to evaluation points: computed in frequency domain via point_source_3d (for evaluation)
        # 3. Loudspeaker to error microphone: calculated here as plant_ir
        # 4. Loudspeaker to evaluation points: computed in frequency domain via point_source_3d (for evaluation)
        # Then: process sample-by-sample to update FxLMS filter coefficients
        
        # Generate plant IR (loudspeaker to error microphone) directly from distance
        # Simple delay-based IR: direct path from speaker to error mic
        pos_spk = pos_anc.speaker
        pos_err = pos_anc.error
        plant_ir = onp.zeros((NUM_SPK, NUM_ERR, FILTER_LENGTH))
        for spk in range(NUM_SPK):
            for err in range(NUM_ERR):
                distance = onp.linalg.norm(pos_spk[spk] - pos_err[err])
                n_delay = int(round(distance / 343 * SAMPLERATE))  # 343 m/s = speed of sound
                if n_delay < FILTER_LENGTH:
                    plant_ir[spk, err, n_delay] = 0.1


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
    
    # Pre-compute primary IR (from source to error mics) for error signal calculation
    # Primary noise: noise from source to error microphones (what we want to cancel)
    if USE_SCATTERING:
        # When scattering=True: use frequency-domain transfer functions from SFE
        # Following ANC: primary = trans_inc.error + trans_sct.error
        Hf_primary = sim_anc.trans_inc.error + sim_anc.trans_sct.error  # (nfreq, num_err, num_src)
        primary_ir = freq_responses_to_ir(Hf_primary, SFE_FREQ, FILTER_LENGTH)  # (num_src, num_err, filter_length)
    else:
        # When scattering=False: generate IR directly from distance (consistent with plant_ir)
        # Simple delay-based IR: direct path from source to error mic
        pos_src = pos_anc.source  # (num_src, 3)
        pos_err = pos_anc.error   # (num_err, 3)
        num_src = pos_src.shape[0]
        primary_ir = onp.zeros((num_src, NUM_ERR, FILTER_LENGTH))
        for src in range(num_src):
            for err in range(NUM_ERR):
                distance = onp.linalg.norm(pos_src[src] - pos_err[err])
                n_delay = int(round(distance / 343 * SAMPLERATE))  # 343 m/s = speed of sound
                if n_delay < FILTER_LENGTH:
                    primary_ir[src, err, n_delay] = 0.1
    
    sim_time = SimulatorTimeDomainANCFxLMS(cfg)
    # Pass primary IR to simulator
    sim_time.primary_ir = primary_ir
    sim_time.run()
    results = sim_time.get_results()

    # ---------------------------------------------
    # ANC evaluation at observation points (like in exp_sfe_50.py)
    # ---------------------------------------------
    print("Computing ANC evaluation at observation points...")
    
    # Get observation points from sim_anc
    pos_obs = pos_anc.observation  # observation points for evaluation
    num_obs = len(pos_obs)
    Nfreq = len(SFE_FREQ)
    
    # Calculate primary sound field at observation points (constant, no ANC)
    # Note: When USE_SCATTERING=False, trans_inc.observation is computed from distance (direct path)
    # via point_source_3d, and trans_sct.observation is zero. This is equivalent to generating
    # IRs from distance and converting to frequency domain, but more efficient for frequency-domain evaluation.
    trans_primary_obs = sim_anc.trans_inc.observation + sim_anc.trans_sct.observation  # (nfreq, num_obs, num_src)
    dist_obs_primary = (trans_primary_obs @ sim_anc.s[:, :, None])[:, :, 0]  # (nfreq, num_obs)
    
    # Calculate convergence of noise reduction at observation points
    # Sample filter weights at different iterations to track convergence
    num_snapshots = min(50, NUM_UPDATE // 100)  # Take 50 snapshots or one every 100 iterations
    snapshot_indices = onp.linspace(0, NUM_UPDATE - 1, num_snapshots, dtype=int)
    
    # Store filter weights at snapshots (we need to modify simulator to save snapshots)
    # For now, we'll compute for initial (zero) and final (converged) weights
    # And approximate intermediate by linear interpolation
    print("Computing noise reduction convergence at observation points...")
    
    # Convert time-domain filter weights to frequency-domain transfer functions
    # Following exp_sfe_50.py: filt_converged shape should be (num_freq, num_spk, num_src)
    Nfft = max(2**int(onp.ceil(onp.log2(FILTER_LENGTH*2))), Nfreq*2)
    # Transfer function from speakers to observation points
    # Note: When USE_SCATTERING=False, trans_inc_spk.observation is computed from distance (direct path)
    # via point_source_3d, and trans_sct_spk.observation is zero.
    trans_spk2obs = sim_anc.trans_inc_spk.observation + sim_anc.trans_sct_spk.observation  # (nfreq, num_obs, num_spk)
    
    # Compute for initial (zero weights) and final (converged) weights
    nr_obs_convergence = []  # List to store NR at different iterations
    
    # Initial state (zero filter weights)
    # filt_converged shape: (num_freq, num_spk, num_src)
    num_src = sim_anc.s.shape[1]  # Usually 1
    filt_init_freq = onp.zeros((Nfreq, NUM_SPK, num_src), dtype=onp.complex128)
    dist_obs_secondary_init = onp.zeros((Nfreq, num_obs, num_src), dtype=onp.complex128)
    for fi in range(Nfreq):
        # Following exp_sfe_50.py line 419: trans_spk2obs @ filt @ source
        dist_obs_secondary_init[fi, :, :] = trans_spk2obs[fi, :, :] @ filt_init_freq[fi, :, :] @ sim_anc.s[fi, :, None]
    dist_obs_total_init = dist_obs_primary[:, :, None] + dist_obs_secondary_init  # (nfreq, num_obs, num_src)
    nr_obs_init = 20 * onp.log10(
        onp.abs(dist_obs_total_init[:, :, 0]) / (onp.abs(dist_obs_primary) + 1e-12)
    )
    nr_obs_convergence.append(onp.mean(nr_obs_init, axis=1))  # Average over observation points
    
    # Final state (converged filter weights)
    # Convert time-domain filter weights to frequency-domain
    # filt_converged shape: (num_freq, num_spk, num_src)
    filt_converged_freq = onp.zeros((Nfreq, NUM_SPK, num_src), dtype=onp.complex128)
    for spk in range(NUM_SPK):
        # Use the converged filter weights (last iteration)
        w_freq = onp.fft.fft(results["filter_weights"][spk], n=Nfft)
        # Map to SFE_FREQ bins
        for fi, freq in enumerate(SFE_FREQ):
            # Find closest FFT bin
            bin_idx = int(round(freq * Nfft / SAMPLERATE))
            if bin_idx < Nfft // 2:
                # For each source, use the same filter (assuming single reference signal)
                for src in range(num_src):
                    filt_converged_freq[fi, spk, src] = w_freq[bin_idx]
    
    # Calculate secondary sound field at observation points with converged filters
    # Following exp_sfe_50.py line 419: dist_obs_secondary = trans_spk2obs @ filt @ source
    dist_obs_secondary = onp.zeros((Nfreq, num_obs, num_src), dtype=onp.complex128)
    for fi in range(Nfreq):
        # Shape: (num_obs, num_spk) @ (num_spk, num_src) @ (num_src, 1) = (num_obs, 1)
        dist_obs_secondary[fi, :, :] = trans_spk2obs[fi, :, :] @ filt_converged_freq[fi, :, :] @ sim_anc.s[fi, :, None]
    
    # Calculate total sound field and noise reduction (final/converged state)
    # Following exp_sfe_50.py: dist_obs_total = dist_obs_primary + dist_obs_secondary
    # dist_obs_primary shape: (nfreq, num_obs), need to add dimension for num_src
    dist_obs_primary_expanded = dist_obs_primary[:, :, None]  # (nfreq, num_obs, 1)
    dist_obs_total = dist_obs_primary_expanded + dist_obs_secondary  # (nfreq, num_obs, num_src)
    
    # Noise reduction in dB: 20*log10(|total| / |primary|)
    # Following exp_sfe_50.py line 498: 20 * log10(|(dist_primary + dist_secondary) / dist_primary|)
    nr_obs = 20 * onp.log10(
        onp.abs(dist_obs_total[:, :, 0]) / (onp.abs(dist_obs_primary) + 1e-12)
    )  # (nfreq, num_obs)
    
    # Average over observation points for each frequency
    nr_obs_mean = onp.mean(nr_obs, axis=1)  # (nfreq,)
    
    # Add final state to convergence
    nr_obs_convergence.append(nr_obs_mean)
    
    # Create convergence plot (initial vs final, with interpolation for visualization)
    # For better visualization, we'll create a simple convergence plot
    # showing improvement from initial to final
    iteration_points = onp.array([0, NUM_UPDATE - 1])
    nr_convergence_array = onp.array(nr_obs_convergence)  # (2, nfreq)
    
    # Plot noise reduction vs frequency
    plt.figure(figsize=(10, 6))
    plt.plot(SFE_FREQ, nr_obs_mean, 'b-', linewidth=2, label='Noise Reduction (mean over obs points)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Noise Reduction (dB)')
    plt.title('ANC Performance at Observation Points (Final/Converged)')
    plt.grid(True)
    plt.legend()
    plt.savefig(output_dir / "nr_observation_points.png", dpi=150)
    plt.close()
    
    # Plot convergence of noise reduction at observation points
    # Plot for a few selected frequencies
    freq_plot_convergence = [200, 300, 400, 500]
    freq_plot_indices_conv = [i for i, f in enumerate(SFE_FREQ) if f in freq_plot_convergence]
    
    if len(freq_plot_indices_conv) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        for fi in freq_plot_indices_conv:
            freq_val = SFE_FREQ[fi]
            # Plot initial and final NR
            ax.plot(iteration_points, nr_convergence_array[:, fi], 
                   marker='o', linewidth=2, label=f'{freq_val:.0f} Hz')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Noise Reduction (dB, mean over obs points)')
        ax.set_title('ANC Convergence at Observation Points')
        ax.grid(True)
        ax.legend()
        plt.savefig(output_dir / "nr_convergence_observation_points.png", dpi=150)
        plt.close()
    
    # Plot spatial distribution for a few frequencies (like in exp_sfe_50.py)
    # Select some frequencies to plot
    freq_plot_indices = [i for i, f in enumerate(SFE_FREQ) if f in [200, 300, 400, 500]]
    if freq_plot_indices and hasattr(config_anc, 'num_obs') and config_anc.num_obs[2] == 1:
        # Prepare distribution for plotting (need shape: (num_freq, num_obs, num_src))
        # dist_obs_total already has shape (nfreq, num_obs, num_src)
        dist_total_plot = dist_obs_total  # (nfreq, num_obs, num_src)
        # For noise reduction, need to add num_src dimension
        nr_plot = nr_obs[:, :, None]  # (nfreq, num_obs, 1)
        
        for fi in freq_plot_indices:
            freq_val = SFE_FREQ[fi]
            
            # Plot total sound field
            try:
                plot_dist(
                    output_dir / f"u_anc_obs_{freq_val:.0f}Hz.pdf",
                    pos_anc,
                    config_anc,
                    dist_total_plot,
                    fi,  # freq_idx
                    color="bwr",
                    vmin=-0.5,
                    vmax=0.5,
                    clabel="Amplitude (real part)",
                    plot_sct_flag=True,
                )
            except Exception as e:
                print(f"Warning: Could not plot distribution for {freq_val}Hz: {e}")
            
            # Plot noise reduction distribution
            try:
                plot_dist(
                    output_dir / f"nr_anc_obs_{freq_val:.0f}Hz.pdf",
                    pos_anc,
                    config_anc,
                    nr_plot,
                    fi,  # freq_idx
                    color="pink",
                    vmin=-30,
                    vmax=0,
                    clabel="Noise Reduction (dB)",
                    plot_sct_flag=True,
                )
            except Exception as e:
                print(f"Warning: Could not plot NR distribution for {freq_val}Hz: {e}")

    # Compute primary error signal from source to error mics (for plotting comparison)
    # Note: primary_ir already computed above, reuse it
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

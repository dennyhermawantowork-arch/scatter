# %% import modules
import datetime
import shutil
from pathlib import Path

# import numpy as np
import autograd.numpy as np
import matplotlib
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import scipy.signal as spsig

from ancsimulation.scatter.config import (  # ConfigMethodFreqDomainANC,
    ConfigFreqDomainANC,
    ConfigFreqDomainSFE,
    ConfigMethodFreqDomainSFE,
    ConfigParamsFreqDomainANC,
    ConfigPlotFreqDomainANC,
    ConfigPlotFreqDomainSFE,
    ConfigPlotPos,
    GridRule,
    ResultParamSearchANC,
)
from ancsimulation.scatter.file import load_opt_param, load_result, search_result_path
from ancsimulation.scatter.plot import (
    plot_anc,
    plot_convergence,
    plot_dist,
    plot_ne,
    plot_nmse,
    plot_params,
    plot_pos,
)
from ancsimulation.scatter.simulator import (
    SimulatorFreqDomainANC,
    SimulatorFreqDomainSFE,
)
from ancsimulation.scatter.utilities import rel2abs

np.set_printoptions(threshold=500)
matplotlib.rcParams["font.family"] = "serif"

# %% experiment condition
# Config for Sound field estimation
# freq = np.linspace(100, 600, 51)
# freq = np.linspace(100, 800, 71)
# freq = np.linspace(10, 1000, 91)
# freq = np.linspace(100, 1000, 10)
# freq = np.linspace(100, 1200, 111)
# freq = np.linspace(100, 1500, 141)
# freq = np.linspace(100, 1500, 15)
# freq = np.array([100, 200, 300, 400, 500])

class BandlimitedNoiseSource:
    """bandpass white noise and normalize so that E[|x^2[n]|]=amp**2/2
    """
    def __init__(self, amplitude, freqLim, samplerate):
        assert len(freqLim) == 2
        assert freqLim[0] < freqLim[1]
        self.amplitude = amplitude
        self.rng = np.random.RandomState(1)

        wp = [freq for freq in freqLim]

        self.filtCoef = spsig.butter(16,
                                     wp,
                                     btype="bandpass",
                                     output="sos",
                                     fs=samplerate)

        testSig = spsig.sosfilt(self.filtCoef, self.rng.normal(size=10000))
        testSigPow = np.mean(testSig**2)
        self.normFactor = np.sqrt(0.5) / np.sqrt(testSigPow)

        self.zi = spsig.sosfilt_zi(self.filtCoef)

    def getSamples(self, numSamples):
        noise = self.rng.normal(size=numSamples) * self.amplitude
        filtNoise, self.zi = spsig.sosfilt(self.filtCoef, noise, zi=self.zi)
        filtNoise *= self.normFactor
        return filtNoise[None, :]

# Generate bandlimited noise from 10 Hz to 1000 Hz with 91 frequencies


# Generate BandlimitedNoiseSource from 50 Hz to 1000 Hz with sampling frequency 2000 Hz
samplerate = 2000
band_noise_source = BandlimitedNoiseSource(amplitude=1.0, freqLim=[150, 500], samplerate=samplerate)

sample_length = 32

# Convert band_noise_source to frequency domain representation
#num_samples = samplerate  # 1 second duration, frequency resolution 1 Hz
num_samples = sample_length  # 32/2000 second duration, frequency resolution 1 Hz
time_samples = band_noise_source.getSamples(num_samples)[0]
fft_noise = np.fft.fft(time_samples)
freqs_fft = np.fft.fftfreq(num_samples, 1/samplerate)
num_freq_fft = len(freqs_fft)

# fill data with frequency 
# To avoid errors when using freqs_fft from FFT, only keep positive frequencies
freq = freqs_fft[freqs_fft > 0]
num_freq = len(freq)

# kode ori
#freq = np.linspace(10, 1000, 91)
#num_freq = len(freq)

# fft_noise contains the frequency domain representation of the noise
# freqs_fft contains the corresponding frequency bins

pos_src = np.array([[2.0, 2.0, 0.0]])
error_region_type = "sphere"
target_region_type = "sphere"
num_err = 32

num_update = 20000
speaker_region_type = "sphere"
num_spk = 25
rad_spk = [1.0]
normalize_eps = 1e-4
amplitude = 10 / np.sqrt(2) + 10 / np.sqrt(2) * 1j
snr_sfe = 40
use_lambda_speaker = True


plot_sfe_flag = True
plot_sfe_convergence_flag = True
plot_sfe_dist_flag = True
plot_anc_flag = True
plot_anc_dist_flag = True
# force_run_sfe = False  # TODO: config_methodの中の設定に移行する
# force_run_anc = False

smoothing_len = 1
start = num_update - 1000
end = num_update
plot_end = num_update

exp_name = "sfe_initial_25"
rad_sct = 0.3
rad_exclude = 0.3
pos_sct = np.array([0.0, 0.0, 0.0])
truncate_kr = 1
truncate_dim_max = None
snr_anc = 40

# Flag to control whether to use scattering in FxLMS or not
use_scattering = False  # Set to True to use scattering (will perform SFE if needed), False to use simple model without scattering

lambda1_init = 1e-2
lambda2_init = 1e-2
rho_init = [-5 / np.sqrt(2), 0, -5 / np.sqrt(2)]
# ANCのグリッドサーチの設定
grid_rule_list = []  # No grid search, use fixed mu_init
interpolate_method_anc = "individual"
freq_plot_sfe = [300, 400]
freq_plot_anc = [100, 200, 300, 400, 500]
freq_plot_params = [300, 400]
power_min_sfe = 30
power_min_anc = 20
nmse_range = None
# nmse_range = (-40, 0)
# ne_range =
nr_range = (-25, 0)


# Config for ANC
beta_spk = 10.0
pos_tgt = np.array([0.0, 0.0, 0.0])
mu_init = 1e-3  # Fixed step size for ANC

# %% both kernel and scatter config_method
config_method_sfe_list = [
    ConfigMethodFreqDomainSFE(
        algo="KI",
        lambda1_array=np.array([0.01]),
        rho_array=np.array([[0.0, 0.0, 0.0]]),
        ki_signal="all",
        label="KRR",
        # label="KI-FxLMS",
        color="gray",
        ls="dotted",
        marker="",
        force_run=False,
    ),
    # ConfigMethodFreqDomainSFE(lkj
    #     algo="KI",
    #     lambda1_array=np.array([0.01]),
    #     rho_array=np.array([[-10.0, -10.0, 0.0]]),
    #     ki_signal="all",
    #     label="KRR(10)",
    #     color="blue",
    #     ls="dotted",
    #     marker="",
    #     force_run=False,
    # ),
    ConfigMethodFreqDomainSFE(
        algo="optparamsall",
        lambda1_array=np.full(num_freq, lambda1_init),
        lambda2_array=np.full(num_freq, lambda2_init),
        rho_array=np.full([num_freq, 3], rho_init),
        max_iter=0,
        calc4logdet="Sigma",
        calc4quadra="Lambda2",
        weight_matrix="G",
        truncate_kr=truncate_kr,
        truncate_dim_max=truncate_dim_max,
        update_param=[],
        tcond=1e-4,
        label="Initial",
        color="blue",
        ls="dotted",
        marker="",
        force_run=False,
    ),
    ConfigMethodFreqDomainSFE(
        algo="optparamseach",
        lambda1_array=np.full(num_freq, lambda1_init),
        lambda2_array=np.full(num_freq, lambda2_init),
        rho_array=np.full([num_freq, 3], rho_init),
        max_iter=100,
        gem_max_iter=10,
        calc4logdet="Sigma",
        calc4quadra="Lambda2",
        weight_matrix="G",
        truncate_kr=truncate_kr,
        truncate_dim_max=truncate_dim_max,
        update_param=["gem_bfgs_autograd"],
        tcond=1e-4,
        label="GEM",
        color="orange",
        ls="dashed",
        marker="",
        force_run=False,
    ),
    ConfigMethodFreqDomainSFE(
        algo="optparamseach",
        lambda1_array=np.full(num_freq, lambda1_init),
        lambda2_array=np.full(num_freq, lambda2_init),
        rho_array=np.full([num_freq, 3], rho_init),
        max_iter=100,
        gem_max_iter=10,
        calc4logdet="Sigma",
        calc4quadra="Lambda2",
        weight_matrix="G",
        truncate_kr=truncate_kr,
        truncate_dim_max=truncate_dim_max,
        update_param=["sb_bfgs_autograd"],
        tcond=1e-4,
        label="AUA",
        color="red",
        ls="dashdot",
        marker="",
        force_run=False,
    ),
    ConfigMethodFreqDomainSFE(
        algo="optparamseach",
        lambda1_array=np.full(num_freq, lambda1_init),
        lambda2_array=np.full(num_freq, lambda2_init),
        rho_array=np.full([num_freq, 3], rho_init),
        max_iter=100,
        calc4logdet="Sigma",
        calc4quadra="Lambda2",
        weight_matrix="G",
        truncate_kr=truncate_kr,
        truncate_dim_max=truncate_dim_max,
        update_param=["all_bfgs_autograd"],
        tcond=1e-4,
        label="DMA",
        # label="KI-sct-FxLMS",
        color="green",
        ls="solid",
        marker="",
        force_run=False,
    ),
]

# %% config for SFE and ANC
# TODO: 対象領域の位置は原点になっている…
if use_scattering:
    config_sfe = ConfigFreqDomainSFE(
        freq=freq,
        snr=snr_sfe,
        amplitude=amplitude,
        rad_sct=rad_sct,
        pos_sct=pos_sct,
        pos_src=pos_src,
        num_err=num_err,
        rad_exclude=rad_exclude,
        error_region_type=error_region_type,
        target_region_type=target_region_type,
    )
    config_anc = ConfigFreqDomainANC(
        freq=freq,
        snr=snr_anc,
        amplitude=amplitude,
        rad_sct=rad_sct,
        pos_sct=pos_sct,
        pos_src=pos_src,
        pos_tgt=pos_tgt,
        num_err=num_err,
        num_spk=num_spk,
        rad_spk=rad_spk,
        rad_exclude=rad_exclude,
        error_region_type=error_region_type,
        target_region_type=target_region_type,
        speaker_region_type=speaker_region_type,
    )
else:
    # No scattering configuration
    config_sfe = None
    config_anc = ConfigFreqDomainANC(
        freq=freq,
        snr=snr_anc,
        amplitude=amplitude,
        rad_sct=0.0,  # No scatterer
        pos_sct=np.array([0.0, 0.0, 0.0]),  # Dummy position
        pos_src=pos_src,
        pos_tgt=pos_tgt,
        num_err=num_err,
        num_spk=num_spk,
        rad_spk=rad_spk,
        rad_exclude=rad_exclude,
        error_region_type=error_region_type,
        target_region_type=target_region_type,
        speaker_region_type=speaker_region_type,
    )

# plot 3D all points before creating simulator
from ancsimulation.scatter.setup import make_pos
if use_scattering:
    pos = make_pos(config_sfe)
    # create output directory early for pre-simulation plot
    output_dir_path = rel2abs(Path("src/figures")) / (datetime.datetime.now().strftime("%Y%m%d%H%M%S") + exp_name)
    output_dir_path.mkdir(parents=True)
    plot_pos(pos, config_sfe, ConfigPlotPos(), output_dir_path / "pos_before_simulation.pdf", show=True)
else:
    # create output directory early for pre-simulation plot
    output_dir_path = rel2abs(Path("src/figures")) / (datetime.datetime.now().strftime("%Y%m%d%H%M%S") + exp_name)
    output_dir_path.mkdir(parents=True)

# plot positions including speakers
pos_anc = make_pos(config_anc)
plot_pos(pos_anc, config_anc, ConfigPlotPos(), output_dir_path / "pos_anc_before_simulation.pdf", show=True)



# %% Sound Field Estimation
# まだ実験していない条件のみでsfeの実行

print(f"exp purpose: {exp_name}")

if use_scattering:
    print("Using scattering model - performing SFE for parameter optimization...")
    sim_sfe = SimulatorFreqDomainSFE(config_sfe)
    new_config_method_sfe_list = []

    # Config Methodごとに、既存の実行結果がない場合は実行する。ただしforce_runがTrueの場合は強制実行する。
    for i, config_method_sfe in enumerate(config_method_sfe_list):
        if config_method_sfe.force_run:
            new_config_method_sfe_list.append(config_method_sfe)
        else:
            result_dir_path = config_method_sfe.result_root_path / sim_sfe.session_dir_path.name
            config_method_sfe.session_dir_path = sim_sfe.session_dir_path
            try:
                _, loaded_config_method = load_result(result_dir_path, config_method_sfe)
                loaded_config_method.label = config_method_sfe.label
                loaded_config_method.color = config_method_sfe.color
                loaded_config_method.ls = config_method_sfe.ls
                loaded_config_method.marker = config_method_sfe.marker
                loaded_config_method.force_run = config_method_sfe.force_run
                config_method_sfe_list[i] = loaded_config_method
            except FileNotFoundError:
                new_config_method_sfe_list.append(config_method_sfe)
    if new_config_method_sfe_list:
        sim_sfe.prepare(new_config_method_sfe_list)
        sim_sfe.run()
else:
    print("Using simple model without scattering - will use default parameters for ANC...")
    sim_sfe = None

# %% Active Noise Control
config_params_anc_list = []
config_method_anc_list = []
new_config_method_anc_list = []

print("Generating transfer functions for ANC...")
sim_anc = SimulatorFreqDomainANC(config_anc)

if use_scattering:
    # sfeの結果からconfig_method_ancのパラメータを決定して生成
    for config_method in config_method_sfe_list:
        result_dir_path = config_method.result_root_path / sim_sfe.session_dir_path.name
        result_sfe, loaded_config_method = load_result(result_dir_path, config_method)
        config_params_anc = ConfigParamsFreqDomainANC(**config_method.__dict__)
        config_params_anc.result_root_path = rel2abs(Path("src/results/freqdomainanc"))
        config_params_anc.timestamp = datetime.datetime.now()
        config_params_anc.lambda1_array = result_sfe.lambda1_opt
        config_params_anc.lambda2_array = result_sfe.lambda2_opt
        config_params_anc.rho_array = result_sfe.rho_opt
        config_params_anc.num_update = num_update
        config_params_anc.grid_rule_list = grid_rule_list
        config_params_anc.session_dir_path = sim_anc.session_dir_path
        config_params_anc.normalize_eps = normalize_eps
        config_params_anc.interpolate_method_anc = interpolate_method_anc
        config_params_anc.beta_speaker = beta_spk
        config_params_anc.use_lambda_speaker = use_lambda_speaker  # lambda speakerを使うかどうか
        config_params_anc.mu_init = mu_init  # Fixed step size
        config_params_anc_list.append(config_params_anc)
        config_method_anc_list += config_params_anc.generate_method_list()
else:
    # Use default parameters without scattering/SFE optimization
    print("Using default parameters for ANC (no scattering model)...")
    for config_method in config_method_sfe_list:
        config_params_anc = ConfigParamsFreqDomainANC(**config_method.__dict__)
        config_params_anc.result_root_path = rel2abs(Path("src/results/freqdomainanc"))
        config_params_anc.timestamp = datetime.datetime.now()
        config_params_anc.lambda1_array = np.full(num_freq, lambda1_init)
        config_params_anc.lambda2_array = np.full(num_freq, lambda2_init)
        config_params_anc.rho_array = np.full([num_freq, 3], rho_init)
        config_params_anc.num_update = num_update
        config_params_anc.grid_rule_list = grid_rule_list
        config_params_anc.session_dir_path = sim_anc.session_dir_path
        config_params_anc.normalize_eps = normalize_eps
        config_params_anc.interpolate_method_anc = interpolate_method_anc
        config_params_anc.beta_speaker = beta_spk
        config_params_anc.use_lambda_speaker = use_lambda_speaker
        config_params_anc.mu_init = mu_init
        config_params_anc_list.append(config_params_anc)
        config_method_anc_list += config_params_anc.generate_method_list()

# まだ実験していない条件のみでancの実行に
# TODO SFEの場合を参考にして，すでに実験したconfig_method_ancがある場合はloadしてconfig_method_anc_listを置き換える。
for i, config_method_anc in enumerate(config_method_anc_list):
    if config_method_anc.force_run:
        new_config_method_anc_list.append(config_method_anc)
    else:
        config_method_anc.session_dir_path = sim_anc.session_dir_path
        result_dir_path = config_method_anc.result_root_path / sim_anc.session_dir_path.name
        try:
            _, loaded_config_method = load_result(result_dir_path, config_method_anc)
            loaded_config_method.label = config_method_anc.label
            loaded_config_method.color = config_method_anc.color
            loaded_config_method.ls = config_method_anc.ls
            loaded_config_method.marker = config_method_anc.marker
            config_method_anc_list[i] = loaded_config_method
        except FileNotFoundError:
            new_config_method_anc_list.append(config_method_anc)
if new_config_method_anc_list:
    sim_anc.prepare(new_config_method_anc_list)
    sim_anc.run()

# %% plot and save SFE result
# save exp conditions
current_file_path = Path(__file__)
shutil.copy(current_file_path, output_dir_path / current_file_path.name)
if use_scattering:
    config_sfe.save(output_dir_path / "config_sfe.yaml")
for idx, config_method_sfe in enumerate(config_method_sfe_list):
    config_method_sfe.save(output_dir_path / f"config_method_sfe_{idx}.yaml")
config_anc.save(output_dir_path / "config_anc.yaml")
for idx, config_params_anc in enumerate(config_params_anc_list):
    config_params_anc.save(output_dir_path / f"config_params_anc_{idx}.yaml")

# Define config_plot_sfe for both scattering and non-scattering cases
config_plot_sfe = ConfigPlotFreqDomainSFE(
    freq_ne_list=freq_plot_sfe,
    freq_convergence_list=freq_plot_params,
    label_list=[cm.label for cm in config_method_sfe_list],
    ls_list=[cm.ls for cm in config_method_sfe_list],
    marker_list=[cm.marker for cm in config_method_sfe_list],
    color_list=[cm.color for cm in config_method_sfe_list],
    ne_max=power_min_sfe,
)

if use_scattering:
    # SFEのNMSEのプロット
    result_sfe_path_list = []
    for config_method_sfe in config_method_sfe_list:
        result_dir_path = config_method_sfe.result_root_path / sim_sfe.session_dir_path.name
        result_sfe_path = search_result_path(result_dir_path, config_method_sfe)
        print("load sfe result: ", result_sfe_path)
        result_sfe_path_list.append(result_sfe_path)

    # SFEの推定音圧分布とNEのプロット
    plot_nmse(config_plot_sfe, result_sfe_path_list, output_dir_path, "sfe_result")
    plot_pos(sim_sfe.pos, config_sfe, ConfigPlotPos(), output_dir_path / "pos_sfe.pdf")

    if plot_sfe_flag:
        plot_params(config_plot_sfe, result_sfe_path_list, output_dir_path, r"$\lambda_1$", "opt_lambda1")
        plot_params(config_plot_sfe, result_sfe_path_list, output_dir_path, r"$\lambda_2$", "opt_lambda2")
        plot_params(config_plot_sfe, result_sfe_path_list, output_dir_path, r"$\beta$", "opt_beta")
        plot_params(config_plot_sfe, result_sfe_path_list, output_dir_path, r"$\theta$", "opt_theta")
        plot_params(config_plot_sfe, result_sfe_path_list, output_dir_path, r"$\phi$", "opt_phi")
        plot_params(config_plot_sfe, result_sfe_path_list, output_dir_path, "Log-likelihood", "opt_likelihood")

    if plot_sfe_dist_flag:
        plot_ne(config_plot_sfe, result_sfe_path_list, output_dir_path, sim=sim_sfe)

    # パラメータのプロット
    if plot_sfe_convergence_flag:
        plot_convergence(config_plot_sfe, result_sfe_path_list, output_dir_path)
else:
    print("Skipping SFE plots since scattering model was not used...")


# %% ANC result with fixed mu
# Using fixed mu_init instead of grid search
opt_result_anc_path_list = []  # config_method_sfe_listの数 x freqの数
opt_nr_list = []
filt_list = []
dist_obs_primary_list = []
dist_obs_secondary_list = []
result_param_search_list = []
for idx, config_params_anc in enumerate(config_params_anc_list):
    if use_scattering:
        result_dir_path = rel2abs(Path("src/results/freqdomainsfe")) / sim_sfe.session_dir_path.name
        lambda1_array, lambda2_array, rho_array = load_opt_param(result_dir_path, config_method)
    # Use fixed mu, so only one configuration per method
    config_method_anc_list = config_params_anc.generate_method_list()
    assert len(config_method_anc_list) == 1, "With fixed mu, should have only one config_method_anc"
    config_method_anc = config_method_anc_list[0]

    result_anc_dir_path = config_method_anc.result_root_path / sim_anc.session_dir_path.name
    result, _ = load_result(result_anc_dir_path, config_method_anc)
    result_path = search_result_path(result_anc_dir_path, config_method_anc)

    # Calculate NR for the fixed mu
    nr = 10 * np.log10(np.average(10 ** (result.nmse_seq[:, start:end] / 10), axis=1))
    opt_nr_list.append(nr)

    # For fixed mu, all frequencies use the same (only) configuration
    opt_result_anc_path_list.append([result_path] * len(freq))

    trans_spk2obs = sim_anc.trans_inc_spk.observation + sim_anc.trans_sct_spk.observation  # 残響込みのスピーカーから観測点への経路
    dist_obs_primary = (sim_anc.trans_inc.observation + sim_anc.trans_sct.observation) @ sim_anc.s[:, :, None]
    dist_obs_secondary = trans_spk2obs @ result.filt_converged @ sim_anc.s[:, :, None]

    dist_obs_primary_list.append(dist_obs_primary[:, :, 0])
    dist_obs_secondary_list.append(dist_obs_secondary[:, :, 0])

    # No grid search, so no opt_params
    result_param_search_list.append(ResultParamSearchANC(opt_nr=nr, opt_params={}))
    # result_param_search.save(output_dir_path / f"result_param_search_{idx}.npz")

# %% plot and save ANC result
plot_pos(sim_anc.pos, config_anc, ConfigPlotPos(), output_dir_path / "pos_anc.pdf")

fig, ax = plt.subplots(figsize=(8, 6))
for opt_nr, label, ls, marker, color in zip(
    opt_nr_list, config_plot_sfe.label_list, config_plot_sfe.ls_list, config_plot_sfe.marker_list, config_plot_sfe.color_list
):
    ax.plot(freq, opt_nr, label=label, linestyle=ls, marker=marker, color=color)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Noise Reduction (dB)")
ax.set_xlim(100, 1000)
ax.set_xticks(np.arange(100, 1001, 100))
if nr_range is not None:
    ax.set_ylim(nr_range)
    ax.set_yticks(np.arange(nr_range[0], nr_range[1] + 1, 5))
else:
    ymin, _ = ax.get_ylim()
    ax.set_ylim([ymin, 0])
    ax.set_yticks(np.arange((ymin // 5) * 5, 1, 5))
ax.grid()
plt.rcParams["font.size"] = 18
fig.savefig(output_dir_path / "anc_result.pdf", bbox_inches="tight", dpi=300)
plt.close(fig)

# ANCでnoise reduction推移のプロットと音圧，noise power分布のプロット
if plot_anc_flag:
    for idx_freq, f in enumerate(freq):
        if f in freq_plot_anc:
            # noise reductionの収束をプロット
            config_plot_anc = ConfigPlotFreqDomainANC(
                freq_idx=idx_freq,
                smoothing_len=smoothing_len,
                end=plot_end,
                label_list=config_plot_sfe.label_list,
                ls_list=config_plot_sfe.ls_list,
                marker_list=config_plot_sfe.marker_list,
                color_list=config_plot_sfe.color_list,
            )  # , ylim=(-50, 0))
            result_anc_path_list = [path_list[idx_freq] for path_list in opt_result_anc_path_list]
            plot_anc(config_plot_anc, result_anc_path_list, output_dir_path, f"conversion_{f}Hz")

            for idx_method, (opt_nr, label, ls, dist_primary, dist_secondary) in enumerate(
                zip(opt_nr_list, config_plot_sfe.label_list, config_plot_sfe.ls_list, dist_obs_primary_list, dist_obs_secondary_list)
            ):
                plot_dist(
                    output_dir_path / f"u_anc_{f}Hz_{idx_method}.pdf",
                    sim_anc.pos,
                    sim_anc.config,
                    dist_primary + dist_secondary,
                    idx_freq,
                    color="bwr",
                    vmin=-0.5,
                    vmax=0.5,
                    clabel="Amplitude (real part)",
                    plot_sct_flag=True,
                )
                plot_dist(
                    output_dir_path / f"np_anc_{f}Hz_{idx_method}.pdf",
                    sim_anc.pos,
                    sim_anc.config,
                    20 * np.log10(np.abs((dist_primary + dist_secondary) / dist_primary)),
                    idx_freq,
                    color="pink",
                    vmin=-power_min_anc,
                    vmax=0,
                    clabel="Normalized power (dB)",
                    plot_sct_flag=True,
                )


# No parameter search plots since we're using fixed mu

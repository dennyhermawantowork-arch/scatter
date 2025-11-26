# %% import modules
import datetime
import shutil
from pathlib import Path

# import numpy as np
import autograd.numpy as np
import matplotlib
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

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
#matplotlib.rcParams["font.family"] = "stix"

# %% experiment condition
# Config for Sound field estimation
# freq = np.linspace(100, 600, 51)
# freq = np.linspace(100, 800, 71)
freq = np.linspace(100, 1000, 91)
# freq = np.linspace(100, 1000, 10)
# freq = np.linspace(100, 1200, 111)
# freq = np.linspace(100, 1500, 141)
# freq = np.linspace(100, 1500, 15)
# freq = np.array([100, 200, 300, 400, 500])
num_freq = len(freq)

pos_src = np.array([[2.0, 2.0, 0.0]])
error_region_type = "sphere"
target_region_type = "sphere"
num_err = 32
snr_sfe = 40
amplitude = 10 / np.sqrt(2) + 10 / np.sqrt(2) * 1j

# num_update = 20000
# speaker_region_type = "sphere"
# num_spk = 25
# rad_spk = [1.0]
# normalize_eps = 1e-4
# use_lambda_speaker = True


plot_sfe_flag = True
plot_sfe_convergence_flag = True
plot_sfe_dist_flag = True

# smoothing_len = 1
# start = num_update - 1000
# end = num_update
# plot_end = num_update

exp_name = "sfe_initial_32"
rad_sct = 0.3
rad_exclude = 0.3
pos_sct = np.array([0.0, 0.0, 0.0])
truncate_kr = 1
truncate_dim_max = None
snr_anc = 40


lambda1_init = 1e-2
lambda2_init = 1e-2
rho_init = [-5 / np.sqrt(2), 0, -5 / np.sqrt(2)]

freq_plot_sfe = [300, 400]
freq_plot_params = [300, 400]
power_min_sfe = 30
nmse_range = None
# nmse_range = (-40, 0)
ne_range = None

# %% both kernel and scatter config_method
config_method_sfe_list = [
    ConfigMethodFreqDomainSFE(
        algo="KI",
        lambda1_array=np.array([0.01]),
        rho_array=np.array([[0.0, 0.0, 0.0]]),
        ki_signal="all",
        label="KRR",
        color="gray",
        ls="dotted",
        marker="",
        force_run=False,
    ),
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
        label="Fixed Params",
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
        color="green",
        ls="solid",
        marker="",
        force_run=False,
    ),
]

# %% config for SFE
# TODO: 対象領域の位置は原点になっている…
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

# plot 3D all points before creating simulator
from ancsimulation.scatter.setup import make_pos
pos = make_pos(config_sfe)
# create output directory early for pre-simulation plot
output_dir_path = rel2abs(Path("src/figures")) / (datetime.datetime.now().strftime("%Y%m%d%H%M%S") + exp_name)
output_dir_path.mkdir(parents=True)
plot_pos(pos, config_sfe, ConfigPlotPos(), output_dir_path / "pos_before_simulation.pdf", show=True)


# %% Sound Field Estimation
# まだ実験していない条件のみでsfeの実行

print(f"exp purpose: {exp_name}")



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

# plot 3D all points before generating new session
plot_pos(sim_sfe.pos, config_sfe, ConfigPlotPos(), output_dir_path / "pos_before_simulation.pdf", show=True)

if new_config_method_sfe_list:
    sim_sfe.prepare(new_config_method_sfe_list)
    sim_sfe.run()

# %% plot and save SFE result
# save exp conditions
output_dir_path = rel2abs(Path("src/figures")) / (datetime.datetime.now().strftime("%Y%m%d%H%M%S") + exp_name)
output_dir_path.mkdir(parents=True)
current_file_path = Path(__file__)
shutil.copy(current_file_path, output_dir_path / current_file_path.name)
config_sfe.save(output_dir_path / "config_sfe.yaml")
for idx, config_method_sfe in enumerate(config_method_sfe_list):
    config_method_sfe.save(output_dir_path / f"config_method_sfe_{idx}.yaml")

# SFEのNMSEのプロット
result_sfe_path_list = []
for config_method_sfe in config_method_sfe_list:
    result_dir_path = config_method_sfe.result_root_path / sim_sfe.session_dir_path.name
    result_sfe_path = search_result_path(result_dir_path, config_method_sfe)
    print("load sfe result: ", result_sfe_path)
    result_sfe_path_list.append(result_sfe_path)

config_plot_sfe = ConfigPlotFreqDomainSFE(
    freq_ne_list=freq_plot_sfe,
    freq_convergence_list=freq_plot_params,
    label_list=[cm.label for cm in config_method_sfe_list],
    ls_list=[cm.ls for cm in config_method_sfe_list],
    marker_list=[cm.marker for cm in config_method_sfe_list],
    color_list=[cm.color for cm in config_method_sfe_list],
    ne_max=power_min_sfe,
)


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
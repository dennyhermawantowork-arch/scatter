# %% import modules
import datetime
import shutil
from pathlib import Path

# import numpy as np
import autograd.numpy as np
import matplotlib
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from numpy.random import default_rng

from ancsimulation.scatter.config import (
    ConfigFreqDomainANC,
    ConfigFreqDomainSFE,
    ConfigMethodFreqDomainANC,
    ConfigMethodFreqDomainSFE,
    ConfigParamsFreqDomainANC,
    ConfigPlotFreqDomainANC,
    ConfigPlotFreqDomainSFE,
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
    plot_nmse_average,
    plot_params,
)
from ancsimulation.scatter.simulator import (
    SimulatorFreqDomainANC,
    SimulatorFreqDomainSFE,
)
from ancsimulation.scatter.utilities import rel2abs

np.set_printoptions(threshold=500)
font_path = "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"
font_prop = FontProperties(fname=font_path)
matplotlib.rcParams["font.family"] = font_prop.get_name()

# %% experiment condition
# Config for Sound field estimation
# freq = np.linspace(100, 600, 51)
# freq = np.linspace(100, 800, 71)
# freq = np.linspace(100, 1000, 91)
freq = np.linspace(100, 1000, 46)
# freq = np.linspace(100, 1000, 11)
# freq = np.linspace(100, 1200, 111)
# freq = np.linspace(100, 1500, 141)
# freq = np.linspace(100, 1500, 15)
# freq = np.array([300, 400, 500])
num_freq = len(freq)

pos_src = np.array([[2.0, 2.0, 0.0]])
error_region_type = "sphere"
target_region_type = "sphere"
num_err = 50

num_update = 20000
speaker_region_type = "sphere"
num_spk = 36
rad_spk = [1.0]
normalize_eps = 1e-4
# amplitude = 2500 / np.sqrt(2) + 2500 / np.sqrt(2) * 1j
amplitude = 10 / np.sqrt(2) + 10 / np.sqrt(2) * 1j
snr_sfe = 40
use_lambda_speaker = True
# mu_array = generate_grid_params(-5, 5, [1, 2, 3, 4, 5, 6, 7, 8, 9])
# mu_array = generate_grid_params(-5, 5, [1])
# mu_array = [0.1]


class ParamGenerator:
    def __init__(self, rng):
        self.rng = default_rng(rng.integers(0, 100000))

    def generate(self, low, high, num, type="uniform", scale="linear", direction=np.array([-1.0, -1.0, 0]), angle=np.pi):
        if type == "uniform" and scale == "linear":
            return self.rng.uniform(low, high, num)
        if type == "uniform" and scale == "log":
            return np.exp(self.rng.uniform(np.log(low), np.log(high), num))
        if type == "sphereuniform" and scale == "log":
            rho_array = np.zeros((num, 3))
            cnt = 0
            while cnt < num:
                r = self.rng.uniform(-1.0, 1.0, 3)
                if np.linalg.norm(r) <= 1.0 and np.arccos(np.dot(r, direction) / (np.linalg.norm(r) * np.linalg.norm(direction))) <= angle:
                    beta = np.exp(self.rng.uniform(np.log(low), np.log(high)))
                    rho_array[cnt] = r / np.linalg.norm(r) * beta
                    cnt += 1
            return rho_array


gen_num = 50
rng = default_rng(42)
# lambda1_gen = ParamGenerator(rng).generate(1e-3, 1e-2, gen_num, "uniform", "log")
lambda1_gen = [1e-2 for _ in range(gen_num)]
# lambda2_gen = ParamGenerator(rng).generate(1e-3, 1e-2, gen_num, "uniform", "log")
lambda2_gen = [1e-2 for _ in range(gen_num)]
rho_gen = ParamGenerator(rng).generate(5, 5, gen_num, "sphereuniform", "log", np.array([-1.0, -1.0, 0]), np.pi / 2)
# rho_gen = [[-5 / np.sqrt(2), -5 / np.sqrt(2), 0.0] for _ in range(gen_num)]

# gen_num = 1
# lambda1_gen = [1e-2]
# lambda2_gen = [1e-2]
# rho_gen = [[-np.sqrt(0.5), 0.0, -np.sqrt(0.5)]]

plot_sfe_flag = False
plot_sfe_convergence_flag = False
plot_sfe_dist_flag = False
plot_anc_flag = False
plot_anc_dist_flag = False
# force_run_sfe = False  # TODO: config_methodの中の設定に移行する
# force_run_anc = False

smoothing_len = 1
start = num_update - 1000
end = num_update
plot_end = num_update

# exp_name = "lambdaは1e-3から1e-2で角度は真値"
exp_name = "lambdaは1e-2で角度は90度以内に一様(mic50,gen_num10)"

rad_sct = 0.3
rad_exclude = 0.3
snr_anc = 40
pos_sct = np.array([0.0, 0.0, 0.0])
truncate_kr = 1
truncate_dim_max = None
# ANCのグリッドサーチの設定
grid_rule_list = [
    # GridRule(param_name="mu_init", rule="log", domain=[1e-5, 1e5], num=11),
    # GridRule(param_name="mu_init", rule="log", domain=[1e-4, 1], num=5),
    # GridRule(param_name="mu_init", rule="enum", domain=[1e-5]),
]
interpolate_method_anc = "individual"
freq_plot_sfe = [300, 400, 500]
freq_plot_anc = [300, 400, 500]
freq_plot_params = [300, 400, 500]
power_min_sfe = 40
power_min_anc = 30
nmse_range = None
# nmse_range = (-40, 0)
# ne_range = None
nr_range = (-25, 0)


# Config for ANC
beta_spk = 0.0
pos_tgt = np.array([0.0, 0.0, 0.0])

# %% both kernel and scatter config_method
config_method_sfe_list = [
    ConfigMethodFreqDomainSFE(
        algo="KI",
        # lambda1_array=np.array([0.01]),
        lambda1_array=np.logspace(-15, 9, 25),
        rho_array=np.array([[0.0, 0.0, 0.0]]),
        ki_signal="all",
        label="KRR",
        color="gray",
        ls="dotted",
        marker="",
    )
]

for lambda1_init, lambda2_init, rho_init in zip(lambda1_gen, lambda2_gen, rho_gen):
    config_method_sfe_list.extend(
        [
            # ConfigMethodFreqDomainSFE(
            #     algo="optparamsall",
            #     lambda1_array=np.full(num_freq, lambda1_init),
            #     lambda2_array=np.full(num_freq, lambda2_init),
            #     rho_array=np.full([num_freq, 3], rho_init),
            #     max_iter=0,
            #     calc4logdet="Sigma",
            #     calc4quadra="Lambda2",
            #     weight_matrix="G",
            #     truncate_kr=truncate_kr,
            #     truncate_dim_max=7,
            #     update_param=[],
            #     tcond=1e-4,
            #     label="Initial",
            #     color="pink",
            #     ls="dotted",
            #     marker="",
            #     force_run=False,
            # ),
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
    )

# %% config for SFE and ANC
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
            config_method_sfe_list[i] = loaded_config_method
        except FileNotFoundError:
            new_config_method_sfe_list.append(config_method_sfe)
if new_config_method_sfe_list:
    sim_sfe.prepare(new_config_method_sfe_list)
    sim_sfe.run()

# %% Active Noise Control
config_params_anc_list = []
config_method_anc_list = []
new_config_method_anc_list = []

if grid_rule_list:
    sim_anc = SimulatorFreqDomainANC(config_anc)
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
        config_params_anc_list.append(config_params_anc)
        config_method_anc_list += config_params_anc.generate_method_list()

    # まだ実験していない条件のみでancの実行に
    # TODO SFEの場合を参考にして，すでに実験したconfig_method_ancがある場合はloadしてconfig_method_anc_listを置き換える。
    for config_method_anc in config_method_anc_list:
        config_method_anc.session_dir_path = sim_anc.session_dir_path
        result_dir_path = config_method_anc.result_root_path / sim_anc.session_dir_path.name
        try:
            search_result_path(result_dir_path, config_method_anc)
        except FileNotFoundError:
            new_config_method_anc_list.append(config_method_anc)
    if new_config_method_anc_list:
        sim_anc.prepare(new_config_method_anc_list)
        sim_anc.run()

# %% plot and save SFE result
# save exp conditions
output_dir_path = rel2abs(Path("src/figures")) / (datetime.datetime.now().strftime("%Y%m%d%H%M%S") + exp_name)
output_dir_path.mkdir(parents=True)
current_file_path = Path(__file__)
shutil.copy(current_file_path, output_dir_path / current_file_path.name)
config_sfe.save(output_dir_path / "config_sfe.yaml")
config_anc.save(output_dir_path / "config_anc.yaml")
for idx, config_method_sfe in enumerate(config_method_sfe_list):
    config_method_sfe.save(output_dir_path / f"config_method_sfe_{idx}.yaml")
for idx, config_params_anc in enumerate(config_params_anc_list):
    config_params_anc.save(output_dir_path / f"config_params_anc_{idx}.yaml")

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

if gen_num == 1:
    plot_nmse(config_plot_sfe, result_sfe_path_list, output_dir_path, "sfe_result")
else:
    plot_nmse_average(config_plot_sfe, result_sfe_path_list, output_dir_path, "sfe_result_average")


# %% grid search for ANC result
# ANCでグリッドサーチ
# mu以外にもグリッドサーチできるようにはしている
# 各周波数について最適なパラメータがあってそれに対応したfilt_convergedがあれば音圧分布が計算できる
opt_result_anc_path_list = []  # config_method_sfe_listの数 x freqの数
opt_nr_list = []
filt_list = []
dist_obs_primary_list = []
dist_obs_secondary_list = []
for idx, config_params_anc in enumerate(config_params_anc_list):
    result_dir_path = rel2abs(Path("src/results/freqdomainsfe")) / sim_sfe.session_dir_path.name
    lambda1_array, lambda2_array, rho_array = load_opt_param(result_dir_path, config_method)
    # 全ての周波数について全てのmuの中から最適なものを選ぶ
    nr_avg = np.zeros((len(freq), config_params_anc.get_num_params()))
    result_path_list = []  # muの数だけある
    config_method_anc_list = config_params_anc.generate_method_list()
    filt_list = []
    for i, config_method_anc in enumerate(config_method_anc_list):
        result_anc_dir_path = config_method_anc.result_root_path / sim_anc.session_dir_path.name
        result = load_result(result_anc_dir_path, config_method_anc)
        result_path_list.append(search_result_path(result_anc_dir_path, config_method_anc))
        nr_avg[:, i] = 10 * np.log10(np.average(10 ** (result.nmse_seq[:, start:end] / 10), axis=1))
        # 分布の計算のためのフィルター
        filt_list.append(result.filt_converged)
    opt_nr = np.nanmin(nr_avg, axis=1)  # 周波数ごとに最適なnrを取得
    opt_nr_list.append(opt_nr)
    opt_param_indice = np.nanargmin(nr_avg, axis=1)  # 周波数ごとに最適なmuのインデックスを取得
    tmp = []
    trans_spk2obs = sim_anc.trans_inc_spk.observation + sim_anc.trans_sct_spk.observation  # 残響込みのスピーカーから観測点への経路
    dist_obs_primary = (sim_anc.trans_inc.observation + sim_anc.trans_sct.observation) @ sim_anc.s[:, :, None]
    dist_obs_secondary = np.zeros_like(dist_obs_primary, dtype=np.complex128)
    for freq_idx, mu_idx in enumerate(opt_param_indice):  # 周波数ごとに最適のmuを取得
        tmp.append(result_path_list[mu_idx])
        dist_obs_secondary[freq_idx, :, :] = trans_spk2obs[freq_idx, :, :] @ filt_list[mu_idx][freq_idx, :, :] @ sim_anc.s[freq_idx, :, None]

    opt_result_anc_path_list.append(tmp)
    dist_obs_primary_list.append(dist_obs_primary[:, :, 0])
    dist_obs_secondary_list.append(dist_obs_secondary[:, :, 0])

    opt_params = {}
    for grid_rule in config_params_anc.grid_rule_list:
        opt_params[grid_rule.param_name] = np.empty_like(freq)

    for idx_freq, opt_param_idx in enumerate(opt_param_indice):
        for param_name in opt_params.keys():
            opt_params[param_name][idx_freq] = getattr(config_method_anc_list[opt_param_idx], param_name)

    result_param_search = ResultParamSearchANC(opt_nr=opt_nr, opt_params=opt_params)
    result_param_search.save(output_dir_path / f"result_param_search_{idx}.npz")

# %% plot and save ANC result
if grid_rule_list:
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
    ymin, _ = ax.get_ylim()
    ax.set_ylim([ymin, 0])
    ax.set_yticks(np.arange((ymin // 10) * 10, 1, 10))
    ax.grid()
    plt.rcParams["font.size"] = 18
    fig.savefig(output_dir_path / "anc_result.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)

# ANCでnoise reduction推移のプロットと音圧，noise power分布のプロット
if plot_anc_flag and grid_rule_list:
    for idx_freq, freq in enumerate(freq):
        if freq in freq_plot_anc:
            # noise reductionの収束をプロット
            config_plot_anc = ConfigPlotFreqDomainANC(
                freq_idx=i,
                smoothing_len=smoothing_len,
                end=plot_end,
                label_list=config_plot_sfe.label_list,
                ls_list=config_plot_sfe.ls_list,
                marker_list=config_plot_sfe.marker_list,
                color_list=config_plot_sfe.color_list,
            )  # , ylim=(-50, 0))
            result_anc_path_list = [path_list[idx_freq] for path_list in opt_result_anc_path_list]
            plot_anc(config_plot_anc, result_anc_path_list, output_dir_path, f"conversion_{freq}Hz")

            for idx_method, (opt_nr, label, ls, dist_primary, dist_secondary) in enumerate(
                zip(opt_nr_list, config_plot_sfe.label_list, config_plot_sfe.ls_list, dist_obs_primary_list, dist_obs_secondary_list)
            ):
                plot_dist(
                    output_dir_path / f"u_anc_{freq}Hz_{idx_method}.pdf",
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
                    output_dir_path / f"np_anc_{freq}Hz_{idx_method}.pdf",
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

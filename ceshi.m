%% 1bMMRELAX 综合测试: 自动定阶(BIC) + RFI参数估计 + RFI时频验证 + 稀疏回波恢复 + DI对比
% 功能升级版:
% 1. 支持直接指定目标 INR 和 SINR，自动倒推环境参数
% 2. 引入 DI (Digital Integration) 算法作为基准对比
% 3. 自动将所有测试数据、波形和评估结果保存为 .mat 文件

clc; clear; close all;

%% 1. 仿真参数设置 (Configuration)
fprintf('========================================================\n');
fprintf('  启动综合测试: 环境自适应 - 算法对标 - 数据固化\n');
fprintf('========================================================\n');

sim_params.Fs = 8e9;           % 采样率 8GHz
sim_params.N = 512;            % 快时间采样点
sim_params.M = 8192;           % 慢时间采样点
sim_params.h_max = 400;        % 阈值范围
sim_params.pulse_width = 0.15e-9; 

% ========================================================
% [修正版]: 严格对齐论文的 SINR / INR 锚定系统
% ========================================================
target_inr  = 10 ;      % 目标干噪比 INR (dB) 
target_sinr = -30.0;  % 目标信干噪比 SINR (dB)

% 1. 先生成一次基准的真实信号 (Scale 永远为 1.0)
% 严格对应论文: "We fix the radar echo signal..."
sim_params.signal_scale = 1.0; 
temp_params = sim_params;
temp_params.RFI_active = false;
temp_params.noise_sigma = 0;
[~, ~, S_base, ~, ~, ~] = new_generate_UWB_data(temp_params);
energy_S = norm(S_base(:), 'fro')^2;

% 2. 根据目标 SINR，计算所需的【总干扰+噪声】能量
target_energy_tot_int = energy_S / (10^(target_sinr / 10));

% 3. 根据目标 INR，将总能量分配给 RFI 和 Noise
ratio_RFI_to_Noise = 10^(target_inr / 10);
target_energy_noise = target_energy_tot_int / (1 + ratio_RFI_to_Noise);
target_energy_RFI   = target_energy_tot_int * ratio_RFI_to_Noise / (1 + ratio_RFI_to_Noise);

% 4. 设定真实噪声 Sigma
% 白噪声能量期望为 N * M * sigma^2
sim_params.noise_sigma = sqrt(target_energy_noise / (sim_params.N * sim_params.M));

% 5. 设定 RFI 真实幅度
base_freqs = [350e6, 500e6, 700e6, 900e6, 1050e6]; 
base_amps  = [150, 300, 200, 150, 250];     
% RFI 总能量期望为 sum(A_k^2 / 2) * N * M
expected_base_energy_RFI = sum(base_amps.^2 / 2) * sim_params.N * sim_params.M;
rfi_scale = sqrt(target_energy_RFI / expected_base_energy_RFI);

sim_params.RFI_freqs = base_freqs;
sim_params.RFI_amps = base_amps * rfi_scale;
sim_params.RFI_active = true;

fprintf('  [环境配置] 目标 INR: %.1f dB | 目标 SINR: %.1f dB\n', target_inr, target_sinr);
fprintf('  [严格对齐] 目标信号保持不变 (Scale = 1.0)\n');
fprintf('  [自动计算] 干扰与噪声放大比例: %.4f\n', rfi_scale);
fprintf('  [自动计算] 真实噪声 Sigma: %.2f\n', sim_params.noise_sigma);

%% 2. 生成仿真数据 (Data Generation)
% 固定随机数种子保证每次测试可复现
rng(2026); 
[Y, H, S_true, R_true, E_true, t_info] = new_generate_UWB_data(sim_params);
S_signal = S_true(:,1); % 真实目标回波（单次快拍）

% --- 验证生成的真实 SINR/INR ---
energy_signal = norm(S_true(:), 'fro')^2;
energy_interference = norm(R_true(:) + E_true(:), 'fro')^2;
current_sinr = 10 * log10(energy_signal / energy_interference);
energy_R = norm(R_true(:), 'fro');
energy_E = norm(E_true(:), 'fro');
current_inr = 20 * log10(energy_R / energy_E);

fprintf('--------------------------------------------------------\n');
fprintf('  [实测环境] 生成 SINR: %.2f dB\n', current_sinr);
fprintf('  [实测环境] 生成 INR:  %.2f dB\n', current_inr);
fprintf('--------------------------------------------------------\n');

%% 3. 运行 1bBIC 自动确定 K 值
fprintf('\n[Step 1] 运行 1bBIC 快速确定 RFI 源数量...\n');
K_search_range = 1:8; 
tic;
[K_est, ~, bic_info, reuse_data] = run_1bBIC(Y, H, K_search_range, sim_params.Fs);
time_bic = toc;
fprintf('  -> 1bBIC 快速扫描完成 (耗时 %.2f 秒)\n', time_bic);
fprintf('  -> 估计出的最佳 K 值: %d\n', K_est);

%% 4. 运行高精度 RFI 参数估计
fprintf('\n[Step 2] 针对 K=%d 运行高精度参数估计...\n', K_est);
fine_opts.max_iter = 100;
fine_opts.ridge = 0.001;
fine_opts.pre_init_omega = reuse_data.pre_init_omega;
fine_opts.pre_init_info  = reuse_data.pre_init_info;

tic;
[R_est, theta_est, diag_info] = run_1bMMRELAX(Y, H, K_est, sim_params.Fs, fine_opts);
time_relax = toc;
fprintf('  -> 高精度估计完成 (耗时 %.2f 秒)\n', time_relax);

%% 5. 运行算法: 稀疏回波恢复 (Proposed)
fprintf('\n[Step 3] 运行稀疏回波恢复算法...\n');
dt = 1/sim_params.Fs;
tau = sim_params.pulse_width; 
pulse_t = (-10:10)' * dt;
pulse_shape = -pulse_t/tau^2 .* exp(-pulse_t.^2/(2*tau^2));
pulse_shape = pulse_shape / max(abs(pulse_shape));

tic;
[s_rec_prop, gamma_rec] = new_recover_sparse_echo(Y, H, R_est, theta_est.lambda, pulse_shape);
time_echo = toc;
nre_prop = 20*log10(norm(S_signal - s_rec_prop) / norm(S_signal));


%% 6. 运行数字积分算法 (DI Method) 对标
fprintf('\n[Step 4] 运行数字积分(DI)算法进行基准对标...\n');
di_params.N = sim_params.N;
di_params.M = sim_params.M;
di_params.h = sim_params.h_max;
di_params.verbose = false;
tic;
[s_di_raw, di_info] = digital_integration(Y, di_params);
% 【严格对齐论文】：不得使用真实信号 S_signal 去计算 alpha_di 进行作弊补偿！
% 完全信任论文公式 (3) 算出的绝对电压值。
s_rec_di = s_di_raw; 
time_di = toc;

nre_di = 20*log10(norm(S_signal - s_rec_di) / norm(S_signal));
fprintf('  -> DI 基准恢复完成 (耗时 %.2f 秒)\n', time_di);
%% 7. 最终性能报告与可视化
fprintf('\n========================================================\n');
fprintf('  最终性能评估 (NRE, 越低越好) @ SINR = %.1f dB\n', current_sinr);
fprintf('--------------------------------------------------------\n');
fprintf('  [基准] 数字积分 (DI) 误差: %8.2f dB\n', nre_di);
fprintf('  [本文] 稀疏恢复 (MM) 误差: %8.2f dB\n', nre_prop);
fprintf('--------------------------------------------------------\n');

figure('Name', 'Echo Recovery Results Comparison', 'Position', [150, 50, 1000, 900]);
x_axis = 1:sim_params.N;
max_val = max(abs(S_signal));
y_limit = [-max_val-50, max_val+50];

% 子图 1: 恶劣电磁环境快照
subplot(3,1,1);
Total_Rx_Signal = S_signal + R_true(:,1) + E_true(:,1);
plot(x_axis, Total_Rx_Signal, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0); hold on;
plot(x_axis, S_signal, 'b', 'LineWidth', 2.0);
title(sprintf('接收信号环境快照 (SINR: %.1f dB, INR: %.1f dB)', current_sinr, current_inr));
legend('总模拟信号 (含强干扰)', '隐藏的真实回波', 'Location', 'best');
ylabel('幅值'); grid on; xlim([1, sim_params.N]);
max_total_amp = max(abs(Total_Rx_Signal));
ylim([-max_total_amp * 1.3, max_total_amp * 1.3]);

% 子图 2: DI 方法恢复结果
subplot(3,1,2);
plot(x_axis, S_signal, 'b--', 'LineWidth', 2.0); hold on;
plot(x_axis, s_rec_di, 'g', 'LineWidth', 1.5);
title(sprintf('DI 方法恢复结果 (NRE: %.2f dB)', nre_di));
ylabel('相对电压'); grid on; xlim([1, sim_params.N]); ylim(y_limit);
legend('真实目标', 'DI 恢复结果', 'Location', 'best');

% 子图 3: Proposed 方法恢复结果
subplot(3,1,3);
plot(x_axis, S_signal, 'b--', 'LineWidth', 2.0); hold on;
plot(x_axis, s_rec_prop, 'r', 'LineWidth', 1.5);
title(sprintf('1bMMRELAX 稀疏恢复结果 (NRE: %.2f dB)', nre_prop));
xlabel('Fast-time Index'); ylabel('物理电压 (V)'); grid on; xlim([1, sim_params.N]); ylim(y_limit);
legend('真实目标', 'Proposed 恢复结果', 'Location', 'best');

%% 8. [新增功能 3]: 数据全部留存固化
save_filename = 'newSINR-30(INR=10).mat';
fprintf('\n[Step 5] 正在保存所有测试数据...\n');
% 补充变量名映射，防止报错
true_freqs = sim_params.RFI_freqs;
true_amps  = sim_params.RFI_amps;
% [新增] 显式提取 BIC 的扫描历史值，方便后续直接 load 出来画 BIC 的 U 型曲线
bic_values_array = bic_info.BIC;
bic_K_range = bic_info.K;

save(save_filename, ...
    'target_inr', 'target_sinr', 'current_inr', 'current_sinr', ...
    'sim_params', 'true_freqs', 'true_amps', ...
    'Y', 'H', 'S_true', 'R_true', 'E_true', 'S_signal', ...
    's_rec_prop', 's_rec_di', 'nre_prop', 'nre_di', ...
    'K_est', 'theta_est', 'R_est', 'bic_info', ...
    'bic_values_array', 'bic_K_range'); 

fprintf('  -> 所有环境参数、波形矩阵及评估结果已写入: %s\n', save_filename);
fprintf('========================================================\n');
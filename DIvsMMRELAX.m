%% 1bMMRELAX 综合测试: 自动定阶(BIC) + RFI参数估计 + RFI时频验证 + 稀疏回波恢复
% 功能:
% 1. 生成含强干扰源的仿真数据，并自动计算噪声以匹配指定的 INR (如 10dB)
% 2. 使用 1bBIC 快速扫描确定干扰源数量 K
% 3. 针对最佳 K 运行高精度参数估计 (RFI Estimation)
% 4. 绘制 RFI 的时域波形对比和频域频谱对比
% 5. 使用 [稀疏恢复算法] 恢复回波并评估性能
% 6. 评估不同 SINR (-25~-40dB) 下的性能并对比 DI 与 MMRELAX 算法
% 7. 将不同 SINR 下的所有恢复波形、BIC信息、仿真配置等导出到 .mat 文件中

clc; clear; close all;

%% 1. 仿真参数设置 (Configuration)
fprintf('========================================================\n');
fprintf('  启动综合测试: 自动定阶 - RFI验证 - 稀疏回波恢复\n');
fprintf('========================================================\n');

sim_params.Fs = 8e9;           % 采样率 8GHz
sim_params.N = 512;            % 快时间采样点
sim_params.M = 2048;           % 慢时间采样点
sim_params.h_max = 400;        % 阈值范围

% --- RFI 干扰源设定 (5个源) ---
true_freqs = [350e6, 500e6, 700e6, 900e6, 1050e6]; 
true_amps  = [150, 300, 200, 150, 250];     

sim_params.RFI_freqs = true_freqs;
sim_params.RFI_amps = true_amps;

% --- 环境参数 (自动瞄准目标 INR) ---
target_inr = 0.0;  % 你想设定的目标 INR (dB)

% 纯数学计算：RFI 是多个正弦波，其理论均方根(RMS)幅度 = sqrt(sum(A_k^2 / 2))
rfi_rms_amplitude = sqrt(sum(true_amps.^2) / 2);
% 倒推所需的噪声标准差 Sigma: INR = 20*log10(RFI_rms / noise_sigma)
sim_params.noise_sigma = rfi_rms_amplitude / (10^(target_inr / 20)); 

sim_params.signal_scale = 1.0; 
sim_params.RFI_active = true;
sim_params.pulse_width = 0.15e-9; % 脉宽统一管理

fprintf('  [配置] 目标设定 INR: %.1f dB\n', target_inr);
fprintf('  [配置] 目标设定 noise_sigma: %.1f dB\n', sim_params.noise_sigma);
fprintf('  [配置] 自动计算真实噪声 Sigma: %.2f\n', sim_params.noise_sigma);
fprintf('  [配置] 信号缩放 Scale: %.2f\n', sim_params.signal_scale);
fprintf('  [配置] 真实 RFI 源数量: %d 个\n', length(true_freqs));

%% 2. 生成仿真数据 (Data Generation)
% [全局种子锁定] 确保前置测试每次跑出来的结果都一样
rng(2024); 
[Y, H, S_true, R_true, E_true, t_info] = new_generate_UWB_data(sim_params);
S_signal = S_true(:,1); 

% --- 计算并显示 SINR / INR ---'fro' 代表的是弗罗贝尼乌斯范数（Frobenius Norm）
energy_signal = norm(S_true(:), 'fro')^2;
energy_interference = norm(R_true(:) + E_true(:), 'fro')^2;
current_sinr = 10 * log10(energy_signal / energy_interference);
energy_R = norm(R_true(:), 'fro');
energy_E = norm(E_true(:), 'fro');
current_inr = 20 * log10(energy_R / energy_E);

fprintf('--------------------------------------------------------\n');
fprintf('  [环境指标] 当前前置测试 SINR: %.2f dB\n', current_sinr);
fprintf('  [环境指标] 当前前置测试 INR:  %.2f dB (理论值 %.1f dB)\n', current_inr, target_inr);
fprintf('--------------------------------------------------------\n');

%% 3. 运行 1bBIC 自动确定 K 值 (Model Order Selection)
fprintf('\n[Step 1] 运行 1bBIC 快速确定 RFI 源数量...\n');
K_search_range = 1:8; 
tic;
[K_est, ~, bic_info, reuse_data] = run_1bBIC(Y, H, K_search_range, sim_params.Fs);
time_bic = toc;
fprintf('  -> 1bBIC 快速扫描完成 (耗时 %.2f 秒)\n', time_bic);
fprintf('  -> 估计出的最佳 K 值: %d\n', K_est);

figure('Name', '1bBIC Model Selection', 'Position', [100, 500, 600, 400]);
plot(bic_info.K, bic_info.BIC, 'b-o', 'LineWidth', 1.5);
xlabel('Model Order (K)'); ylabel('BIC Value');
title(sprintf('1bBIC Cost Function (SINR = %.1f dB)', current_sinr)); grid on;
xline(length(true_freqs), 'g--', 'True K'); xline(K_est, 'r--', 'Est K');
legend('BIC Curve', 'True K', 'Est K');

%% 4. 运行高精度 RFI 参数估计 (High Precision Estimation)
fprintf('\n[Step 2] 针对 K=%d 运行高精度参数估计...\n', K_est);
fine_opts.max_iter = 100;
fine_opts.ridge = 0.001;
fine_opts.pre_init_omega = reuse_data.pre_init_omega;
fine_opts.pre_init_info  = reuse_data.pre_init_info;

tic;
[R_est, theta_est, diag_info] = run_1bMMRELAX(Y, H, K_est, sim_params.Fs, fine_opts);
time_relax = toc;
fprintf('  -> 高精度估计完成 (耗时 %.2f 秒)\n', time_relax);
fprintf('  -> 最终估计 Lambda: %.4f (Sigma: %.2f)\n', theta_est.lambda, theta_est.sigma);

%% 5. RFI 验证与可视化 (时频图)
fprintf('\n[Step 2.5] 正在生成 RFI 时频对比图...\n');
r_true_slice = R_true(:,1); r_est_slice = R_est(:,1); t_ns = t_info.t_fast * 1e9;
figure('Name', 'RFI Estimation Analysis', 'Position', [100, 100, 1000, 800]);
subplot(2,1,1);
plot(t_ns, r_true_slice, 'k', 'LineWidth', 1.5); hold on;
plot(t_ns, r_est_slice, 'r--', 'LineWidth', 1.5);
title(sprintf('RFI 时域波形对比 (SINR=%.1f dB, INR=%.1f dB)', current_sinr, current_inr));
xlabel('Time (ns)'); ylabel('Amplitude (V)');
legend('真实 RFI', '估计 RFI', 'Location', 'best'); grid on; xlim([0, max(t_ns)]);

subplot(2,1,2);
N_fft = 2^nextpow2(sim_params.N * 4); 
f_axis = (0:(N_fft/2)) * sim_params.Fs / N_fft / 1e6;
P1_true = abs(fft(r_true_slice, N_fft)/sim_params.N); P1_true = P1_true(1:N_fft/2+1);
P1_est = abs(fft(r_est_slice, N_fft)/sim_params.N); P1_est = P1_est(1:N_fft/2+1);
plot(f_axis, 20*log10(P1_true + 1e-6), 'k', 'LineWidth', 1.5); hold on;
plot(f_axis, 20*log10(P1_est + 1e-6), 'r--', 'LineWidth', 1.5);
title('RFI 频谱对比'); xlabel('Frequency (MHz)'); ylabel('Magnitude (dB)');
legend('真实 RFI', '估计 RFI'); grid on; xlim([0, sim_params.Fs/2/1e6]);

%% 6. 运行算法: 稀疏回波恢复
fprintf('\n[Step 3] 运行稀疏回波恢复算法...\n');
dt = 1/sim_params.Fs; tau = sim_params.pulse_width; 
pulse_t = (-10:10)' * dt;
pulse_shape = -pulse_t/tau^2 .* exp(-pulse_t.^2/(2*tau^2));
pulse_shape = pulse_shape / max(abs(pulse_shape));

tic;
[s_rec, gamma_rec] = new_recover_sparse_echo(Y, H, R_est, theta_est.lambda, pulse_shape);
time_echo = toc;
fprintf('  -> [本文] 稀疏回波恢复完成 (耗时 %.2f 秒)\n', time_echo);

%% 7. 结果绘图
figure('Name', 'Echo Recovery Results', 'Position', [150, 50, 1000, 900]);
x_axis = 1:sim_params.N;

subplot(2,1,1);
Total_Rx_Signal = S_signal + R_true(:,1) + E_true(:,1);
plot(x_axis, Total_Rx_Signal, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0); hold on;
plot(x_axis, S_signal, 'b', 'LineWidth', 2.0);
legend('总接收信号 (干扰+噪声+回波)', '目标回波');
ylabel('幅值'); grid on; xlim([1, sim_params.N]);
max_total_amp = max(abs(Total_Rx_Signal)); ylim([-max_total_amp * 1.3, max_total_amp * 1.3]);

subplot(2,1,2);
plot(x_axis, S_signal, 'b--', 'LineWidth', 2.0); hold on;
plot(x_axis, s_rec, 'r', 'LineWidth', 1.5);
title('回波恢复效果');
xlabel('Fast-time Index'); ylabel('电压 (V)'); 
legend('真实目标', '稀疏恢复'); grid on; xlim([1, sim_params.N]);
max_val = max(abs(S_signal)); ylim([-max_val-120, max_val+120]); 

%% 8. 性能指标计算
nre_prop = 20*log10(norm(S_signal - s_rec) / norm(S_signal));
fprintf('\n--------------------------------------------------------\n');
fprintf('最终性能评估 (NRE, 越低越好):\n');
fprintf('  本文稀疏恢复法误差: %.2f dB\n', nre_prop);
fprintf('--------------------------------------------------------\n');

%% 9. 在不同 SINR 下的性能对比 (MMRELAX vs DI)
fprintf('\n========================================================\n');
fprintf('[Step 4] 运行不同 SINR 下的性能对比测试 (MMRELAX vs DI)\n');
fprintf('========================================================\n');

target_sinrs = [-30, -35, -40]; 
num_tests = length(target_sinrs);
sinr_results = zeros(num_tests, 1);
inr_results = zeros(num_tests, 1);
nre_prop_results = zeros(num_tests, 1);
nre_di_results = zeros(num_tests, 1);

% --- [新增] 预分配空间，用于保存每次测试的波形 ---
S_true_all = zeros(sim_params.N, num_tests);     % 每次缩放后的真实目标回波
s_rec_prop_all = zeros(sim_params.N, num_tests); % 本文算法恢复的回波
s_rec_di_all = zeros(sim_params.N, num_tests);   % DI方法恢复的回波

% --- [消除噪声随机涨落的核心设计] ---
fixed_seed = 8888; 

sim_params_base = sim_params;
sim_params_base.signal_scale = 1.0; 
% 注意：此处不再强行覆盖 noise_sigma，它将完美继承上面计算出的对应 10dB INR 的恶劣噪声底

% 第一次生成基准数据，计算基础干扰能量
rng(fixed_seed); 
[~, H_base, S_base, R_base, E_base, ~] = new_generate_UWB_data(sim_params_base);
energy_sig_fixed = norm(S_base(:), 'fro')^2;
energy_int_base = norm(R_base(:) + E_base(:), 'fro')^2;

di_params.N = sim_params.N; di_params.M = sim_params.M;
di_params.h = sim_params.h_max; di_params.verbose = false;

test_opts.max_iter = 60;  
test_opts.ridge = 0.001;
test_opts.pre_init_omega = reuse_data.pre_init_omega;
test_opts.pre_init_info  = reuse_data.pre_init_info;

for idx = 1:num_tests
    target_sinr = target_sinrs(idx);
    fprintf('\n--- 测试 %d/%d (目标 SINR = %d dB) ---\n', idx, num_tests, target_sinr);
    
    target_sig_energy = energy_int_base * 10^(target_sinr / 10);
    k_scale = sqrt(target_sig_energy / energy_sig_fixed);
    
    sim_params_test = sim_params_base;
    sim_params_test.signal_scale = k_scale; 
    
    rng(fixed_seed); 
    [Y_test, H_test, S_true_test, R_true_test, E_true_test, ~] = new_generate_UWB_data(sim_params_test);
    S_signal_test = S_true_test(:,1); 
    
    energy_int_test = norm(R_true_test(:) + E_true_test(:), 'fro')^2;
    sinr_results(idx) = 10 * log10(norm(S_true_test(:), 'fro')^2 / energy_int_test);
    
    energy_R_test = norm(R_true_test(:), 'fro'); energy_E_test = norm(E_true_test(:), 'fro');
    inr_results(idx) = 20 * log10(energy_R_test / energy_E_test);
    
    fprintf('  实际生成 SINR: %.2f dB | INR: %.2f dB\n', sinr_results(idx), inr_results(idx));
    
    % --- 运行 DI 基准 ---
    delta_h = 2 * sim_params_test.h_max / (sim_params_test.M - 1);
    s_di_test = (delta_h * sum(0.5 * (Y_test + 1), 2)) - sim_params_test.h_max - delta_h;
    
    alpha_di = (S_signal_test' * s_di_test) / (s_di_test' * s_di_test + 1e-12);
    s_di_opt = s_di_test * alpha_di;
    nre_di_results(idx) = 20*log10(norm(S_signal_test - s_di_opt) / norm(S_signal_test));
    fprintf('  [DI 方法] NRE: %.2f dB\n', nre_di_results(idx));
    
    % --- 运行 Proposed 方法 ---
    [R_est_test, theta_est_test, ~] = run_1bMMRELAX(Y_test, H_test, K_est, sim_params.Fs, test_opts);
    [s_rec_test, ~] = new_recover_sparse_echo(Y_test, H_test, R_est_test, theta_est_test.lambda, pulse_shape);
    nre_prop_results(idx) = 20*log10(norm(S_signal_test - s_rec_test) / norm(S_signal_test));
    fprintf('  [Proposed] NRE: %.2f dB\n', nre_prop_results(idx));
    
    % --- [新增] 记录并保存波形 ---
    S_true_all(:, idx) = S_signal_test;
    s_rec_di_all(:, idx) = s_di_opt;
    s_rec_prop_all(:, idx) = s_rec_test;
end

%% 10. 绘制 SINR vs NRE 对比曲线
[sinr_sorted, sort_idx] = sort(sinr_results);
nre_prop_sorted = nre_prop_results(sort_idx);
nre_di_sorted = nre_di_results(sort_idx);

figure('Name', 'DI vs Proposed Algorithm (NRE vs SINR)', 'Position', [250, 150, 700, 500]);
plot(sinr_sorted, nre_prop_sorted, 'b-o', 'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', 'b');
hold on;
plot(sinr_sorted, nre_di_sorted, 'r-s', 'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', 'r');

grid on;
xlabel('SINR (dB)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Output NRE (dB)', 'FontSize', 12, 'FontWeight', 'bold');
title(sprintf('不同 SINR 下回波恢复性能对比 (INR ≈ %.1f dB)', target_inr), 'FontSize', 14, 'FontWeight', 'bold');
legend('Proposed Algorithm', 'DI Method', 'Location', 'best', 'FontSize', 11);

%% 11. 导出全面数据
mat_filename = 'results0.mat';

% [升级] 追加保存波形矩阵、BIC数据、以及仿真配置
save(mat_filename, 'target_sinrs', 'sinr_results', 'inr_results', ...
    'nre_prop_results', 'nre_di_results', 'sinr_sorted', 'nre_prop_sorted', 'nre_di_sorted', ...
    'S_true_all', 's_rec_prop_all', 's_rec_di_all', ... % 波形数据 (尺寸: N x 测试次数)
    'K_est', 'bic_info', ...                            % 1bBIC 数据
    'sim_params_base');                                 % 仿真环境配置

fprintf('\n========================================================\n');
fprintf('  所有测试及绘图完毕！数据已保存至: %s\n', mat_filename);
fprintf('  (提示: 已保存不同SINR下的波形矩阵 S_true_all, s_rec_prop_all, s_rec_di_all)\n');
fprintf('========================================================\n');
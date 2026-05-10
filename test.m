%% 1bMMRELAX 综合测试: 自动定阶(BIC) + RFI参数估计 + RFI时频验证 + 稀疏回波恢复
% 功能:
% 1. 生成含强干扰源的仿真数据，并计算当前 SINR
% 2. 使用 1bBIC 快速扫描确定干扰源数量 K
% 3. 针对最佳 K 运行高精度参数估计 (RFI Estimation)
% 4. 绘制 RFI 的时域波形对比和频域频谱对比
% 5. 使用 [稀疏恢复算法] 恢复回波并评估性能

clc; clear; close all;

%% 1. 仿真参数设置 (Configuration)
fprintf('========================================================\n');
fprintf('  启动综合测试: 自动定阶 - RFI验证 - 稀疏回波恢复\n');
fprintf('========================================================\n');

sim_params.Fs = 8e9;           % 采样率 8GHz
sim_params.N = 512;            % 快时间采样点
sim_params.M = 2048;           % 慢时间采样点
sim_params.h_max = 400;        % 阈值范围

% --- 环境参数 ---
sim_params.noise_sigma = 344.0;   % 物理热噪声
% 修改此处以改变 SINR
%sim_params.signal_scale = 0.68; % 对应 SINR ≈ -20 dB            max=238
%sim_params.signal_scale = 0.38; % 对应 SINR ≈ -25 dB        `   max=133
%sim_params.signal_scale = 0.21;   % 对应 SINR ≈ -30 dB (极强干扰) max=73.5
sim_params.signal_scale = 0.68;   % 对应 SINR ≈ -30 dB (极强干扰) max=73.5

sim_params.RFI_active = true;
sim_params.pulse_width = 0.15e-9; % 脉宽统一管理

% --- RFI 干扰源设定 (5个源) ---
true_freqs = [350e6, 500e6, 700e6, 900e6, 1050e6]; 
true_amps  = [150, 300, 200, 150, 250];     

sim_params.RFI_freqs = true_freqs;
sim_params.RFI_amps = true_amps;

fprintf('  [配置] 真实噪声 Sigma: %.1f\n', sim_params.noise_sigma);
fprintf('  [配置] 信号缩放 Scale: %.2f\n', sim_params.signal_scale);
fprintf('  [配置] 真实 RFI 源数量: %d 个\n', length(true_freqs));

%% 2. 生成仿真数据 (Data Generation)
% 注意：需确保目录下有 new_generate_UWB_data.m
[Y, H, S_true, R_true, E_true, t_info] = new_generate_UWB_data(sim_params);
S_signal = S_true(:,1); % 真实目标回波（单次快拍）

% --- 计算并显示 SINR ---
energy_signal = norm(S_true(:), 'fro')^2;
energy_interference = norm(R_true(:) + E_true(:), 'fro')^2;
current_sinr = 10 * log10(energy_signal / energy_interference);

fprintf('--------------------------------------------------------\n');
fprintf('  [环境指标] 当前 SINR: %.2f dB\n', current_sinr);
fprintf('--------------------------------------------------------\n');

%% 3. 运行 1bBIC 自动确定 K 值 (Model Order Selection)
fprintf('\n[Step 1] 运行 1bBIC 快速确定 RFI 源数量...\n');

K_search_range = 1:10; 

tic;
% 调用优化后的 1bBIC
[K_est, ~, bic_info, reuse_data] = run_1bBIC(Y, H, K_search_range, sim_params.Fs);
time_bic = toc;

fprintf('  -> 1bBIC 快速扫描完成 (耗时 %.2f 秒)\n', time_bic);
fprintf('  -> 估计出的最佳 K 值: %d\n', K_est);

if K_est == length(true_freqs)
    fprintf('  -> [结果] 阶数估计正确 (PASS)\n');
else
    fprintf('  -> [结果] 阶数估计偏差 (WARNING)\n');
end

% 绘制 BIC 曲线
figure('Name', '1bBIC Model Selection', 'Position', [100, 500, 600, 400]);
plot(bic_info.K, bic_info.BIC, 'b-o', 'LineWidth', 1.5);
xlabel('Model Order (K)'); ylabel('BIC Value');
title(sprintf('1bBIC Cost Function (SINR = %.1f dB)', current_sinr)); grid on;
xline(length(true_freqs), 'g--', 'True K');
xline(K_est, 'r--', 'Est K');
legend('BIC Curve', 'True K', 'Est K');

%% 4. 运行高精度 RFI 参数估计 (High Precision Estimation)
fprintf('\n[Step 2] 针对 K=%d 运行高精度参数估计...\n', K_est);

fine_opts.max_iter = 100;
fine_opts.ridge = 0.001;

% 复用初始化结果
fprintf('  -> [优化] 复用 Step 1 的频率初始化结果...\n');
fine_opts.pre_init_omega = reuse_data.pre_init_omega;
fine_opts.pre_init_info  = reuse_data.pre_init_info;

tic;
[R_est, theta_est, diag_info] = run_1bMMRELAX(Y, H, K_est, sim_params.Fs, fine_opts);
time_relax = toc;

fprintf('  -> 高精度估计完成 (耗时 %.2f 秒)\n', time_relax);
fprintf('  -> 最终估计 Lambda: %.4f (Sigma: %.2f)\n', theta_est.lambda, theta_est.sigma);

%% 5. RFI 验证与可视化 (时频图)
fprintf('\n[Step 2.5] 正在生成 RFI 时频对比图...\n');

r_true_slice = R_true(:,1);
r_est_slice = R_est(:,1);
t_ns = t_info.t_fast * 1e9;

figure('Name', 'RFI Estimation Analysis', 'Position', [100, 100, 1000, 800]);

subplot(2,1,1);
plot(t_ns, r_true_slice, 'k', 'LineWidth', 1.5); hold on;
plot(t_ns, r_est_slice, 'r--', 'LineWidth', 1.5);
title(sprintf('RFI 时域波形对比 (SINR=%.1f dB)', current_sinr));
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

dt = 1/sim_params.Fs;
tau = sim_params.pulse_width; 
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

% 子图 1: 原始恶劣环境 (显示总接收信号 vs 纯净回波)
subplot(3,1,1);

% --- 1. 计算总接收模拟信号 (Analog Input) ---
% 这是 ADC 采样前天线接收到的真实电压总和
Total_Rx_Signal = S_signal + R_true(:,1) + E_true(:,1);

% --- 2. 绘图 ---
% 绘制总信号 (深灰色，代表恶劣的实际环境)
plot(x_axis, Total_Rx_Signal, 'Color', [0.5 0.5 0.5], 'LineWidth', 1.0); hold on;
% 绘制真实目标回波 (蓝色加粗，作为参考，显示目标有多微弱)
plot(x_axis, S_signal, 'b', 'LineWidth', 2.0);
legend('总接收信号 (干扰+噪声+回波)', '目标回波');
ylabel('幅值'); 
grid on; 
xlim([1, sim_params.N]);

% 自动调整 Y 轴范围，以包含整个干扰信号的幅度
max_total_amp = max(abs(Total_Rx_Signal));
ylim([-max_total_amp * 1.3, max_total_amp * 1.3]);

% 子图 2: 恢复结果
subplot(3,1,2);
plot(x_axis, S_signal, 'b--', 'LineWidth', 2.0); hold on;       % 真实目标
plot(x_axis, s_rec, 'r', 'LineWidth', 1.5);                  % 本文算法
title('回波恢复效果');
xlabel('Fast-time Index'); ylabel('电压 (V)'); 
legend('真实目标', '稀疏恢复'); 
grid on; xlim([1, sim_params.N]);

% 动态调整Y轴
max_val = max(abs(S_signal));
ylim([-max_val-120, max_val+120]); 


%% 8. 性能指标计算
nre_prop = 20*log10(norm(S_signal - s_rec) / norm(S_signal));

fprintf('\n--------------------------------------------------------\n');
fprintf('最终性能评估 (NRE, 越低越好):\n');
fprintf('  本文稀疏恢复法误差: %.2f dB\n', nre_prop);
fprintf('--------------------------------------------------------\n');

if nre_prop < -10
    fprintf('  -> [结论] 恢复效果优秀 (PASS)\n');
else
    fprintf('  -> [结论] 恢复效果一般或存在残留误差 (WARNING)\n');
end
fprintf('--------------------------------------------------------\n');
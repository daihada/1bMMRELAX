%% 专用结果展示脚本: 自动加载数据并生成高清图表 (Display Results)
% 功能: 
% 1. 读取 test_comprehensive_results.mat
% 2. 打印核心性能指标报告
% 3. 绘制 1bBIC 阶数选择曲线
% 4. 绘制 RFI 时频域估计对比图 (横坐标修改为采样点)
% 5. 绘制 DI 与 1bMMRELAX 稀疏恢复的最终波形对比图
clc; clear; close all;

%% 1. 加载数据
filename = 'newSINR-30(INR=10).mat';
if ~exist(filename, 'file')
    error('找不到数据文件 %s，请先运行 test.m 生成数据！', filename);
end

fprintf('========================================================\n');
fprintf('  [Data Loader] 正在加载测试数据...\n');
load(filename);
fprintf('  -> 数据加载成功！\n');
fprintf('========================================================\n');

%% 2. 打印核心测试报告
fprintf('\n--------------------------------------------------------\n');
fprintf('  【 综 合 测 试 报 告 】\n');
fprintf('--------------------------------------------------------\n');
fprintf('  环境设定: 目标 SINR = %6.1f dB | 目标 INR = %6.1f dB\n', target_sinr, target_inr);
fprintf('  实际生成: 实际 SINR = %6.2f dB | 实际 INR = %6.2f dB\n', current_sinr, current_inr);
fprintf('  --------------------------------------------------\n');
fprintf('  1bBIC 估计干扰源数量 (K): %d (真实数量: %d)\n', K_est, length(true_freqs));
fprintf('  最终噪声底估计 (Sigma)  : %.2f (真实设定: %.2f)\n', theta_est.sigma, sim_params.noise_sigma);
fprintf('  --------------------------------------------------\n');
fprintf('  [性能对标] NRE (Normalized Reconstruction Error):\n');
fprintf('    - 传统 DI 方法      : %8.2f dB\n', nre_di);
fprintf('    - Proposed 稀疏恢复 : %8.2f dB\n', nre_prop);
fprintf('--------------------------------------------------------\n');

%% 3. 基础时间/频率轴重建
Fs = sim_params.Fs;
N = sim_params.N;
x_axis = 1:N; % 直接使用采样点序号 (1 到 512)

%% 4. 绘图 1: 1bBIC 模型阶数选择曲线
figure('Name', 'Fig 1: 1bBIC Curve', 'Position', [100, 100, 600, 450]);
plot(bic_info.K, bic_info.BIC, 'b-o', 'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', 'b');
hold on; grid on;
% 标记真实 K 和估计 K
xline(length(true_freqs), 'g--', 'True K', 'LineWidth', 2, 'LabelVerticalAlignment', 'bottom');
xline(K_est, 'r-.', 'Est K', 'LineWidth', 2, 'LabelVerticalAlignment', 'top');
xlabel('假定干扰源数量 / Model Order (K)', 'FontSize', 12, 'FontWeight', 'bold'); 
ylabel('1bBIC 评价值', 'FontSize', 12, 'FontWeight', 'bold');
title(sprintf('1bBIC 惩罚函数曲线 (SINR = %.1f dB)', current_sinr), 'FontSize', 14);
legend('1bBIC 曲线', '真实阶数', '估计阶数', 'FontSize', 11, 'Location', 'best');

%% 5. 绘图 2: RFI 时域与频域恢复对比
figure('Name', 'Fig 2: RFI Estimation (Time & Frequency)', 'Position', [150, 150, 900, 700]);

% RFI 时域波形对比 (已修改为采样点横坐标)
subplot(2,1,1);
plot(x_axis, R_true(:,1), 'k', 'LineWidth', 2); hold on;
plot(x_axis, R_est(:,1), 'r--', 'LineWidth', 2);
title(sprintf('RFI 时域波形对齐 (K=%d)', K_est), 'FontSize', 14);
xlabel('快时间采样点 (Fast-time Index)', 'FontSize', 12); % 修改了 X 轴标签
ylabel('电压幅值 (V)', 'FontSize', 12);
legend('真实的 RFI 叠加波形', '1bMMRELAX 提取的 RFI', 'Location', 'best', 'FontSize', 11);
grid on; xlim([1, N]); % 修改了 X 轴范围限制为 1 到 512

% RFI 频域波形对比 (FFT)
subplot(2,1,2);
N_fft = 4096; % 高分辨率 FFT
f_axis = (0:(N_fft/2)) * Fs / N_fft / 1e6; % 转换为 MHz
P1_true = abs(fft(R_true(:,1), N_fft)/N); P1_true = P1_true(1:N_fft/2+1);
P1_est = abs(fft(R_est(:,1), N_fft)/N); P1_est = P1_est(1:N_fft/2+1);
plot(f_axis, 20*log10(P1_true + 1e-6), 'k', 'LineWidth', 2); hold on;
plot(f_axis, 20*log10(P1_est + 1e-6), 'r--', 'LineWidth', 2);
title('RFI 频谱重构对比', 'FontSize', 14); 
xlabel('频率 (MHz)', 'FontSize', 12); 
ylabel('功率谱密度 (dB)', 'FontSize', 12);
legend('真实 RFI 频谱', '估计 RFI 频谱', 'FontSize', 11);
grid on; xlim([0, Fs/2/1e6]);

%% 6. 绘图 3: 恶劣电磁环境快照
figure('Name', 'Fig 3: Environment Snapshot', 'Position', [200, 200, 900, 350]);
Total_Rx_Signal = S_signal + R_true(:,1) + E_true(:,1);
plot(x_axis, Total_Rx_Signal, 'Color', [0.7 0.7 0.7], 'LineWidth', 1.0); hold on;
plot(x_axis, S_signal, 'b', 'LineWidth', 2.0);
title(sprintf('接收机天线端模拟信号快照 (极低 SINR = %.1f dB)', current_sinr), 'FontSize', 14);
legend('总模拟信号 (微弱回波已被淹没)', '隐藏的真实目标', 'Location', 'best', 'FontSize', 11);
xlabel('快时间采样点 (Fast-time Index)', 'FontSize', 12);
ylabel('绝对电压 (V)', 'FontSize', 12); grid on; xlim([1, N]);
max_total = max(abs(Total_Rx_Signal)); ylim([-max_total*1.2, max_total*1.2]);

%% --- 计算统一的 Y 轴物理范围，保证公平对比 ---
max_val = max(abs(S_signal));
y_limit = [-max_val-100, max_val+100];

%% 7. 绘图 4: 1bMMRELAX 稀疏重构 (Proposed Method)
figure('Name', 'Fig 4: Proposed Method Recovery', 'Position', [250, 250, 900, 400]);
plot(x_axis, S_signal, 'b--', 'LineWidth', 2.0); hold on;
plot(x_axis, s_rec_prop, 'r', 'LineWidth', 1.5);
title(sprintf('基于 1bMMRELAX 的稀疏恢复 (Proposed) | NRE: %.2f dB', nre_prop), 'FontSize', 14);
xlabel('快时间采样点 (Fast-time Index)', 'FontSize', 12); 
ylabel('物理电压 (V)', 'FontSize', 12); grid on; xlim([1, N]); ylim(y_limit);
legend('真实目标', 'Proposed 重构波形', 'Location', 'best', 'FontSize', 11);

%% 8. 绘图 5: 传统数字积分 (DI Method)
figure('Name', 'Fig 5: DI Method Recovery', 'Position', [300, 300, 900, 400]);
plot(x_axis, S_signal, 'b--', 'LineWidth', 2.0); hold on;
plot(x_axis, s_rec_di, 'g', 'LineWidth', 1.5);
title(sprintf('传统数字积分 (DI Method) 恢复结果 | NRE: %.2f dB', nre_di), 'FontSize', 14);
xlabel('快时间采样点 (Fast-time Index)', 'FontSize', 12); 
ylabel('物理电压 (V)', 'FontSize', 12); grid on; xlim([1, N]); ylim(y_limit);
legend('真实目标', 'DI 重构波形', 'Location', 'best', 'FontSize', 11);

fprintf('\n  [图表生成完成] 请查看弹出的 5 个高清 Figure 窗口。\n');
fprintf('========================================================\n');
function [omega_init, freq_init_info] = fast_frequency_init(Y, params)
% FAST_FREQUENCY_INIT - 快速频率初始化算法
% 此函数使用MM技术和ADMM求解器对RFI源进行粗频率估计。
% 利用RFI频谱的稀疏性和群稀疏结构。
%% 参数提取
N = params.N;
M = params.M;
Q = params.Q;                    % 频率网格点数
Kmax = 10;                       % 最大RFI源数量
zeta1 = params.zeta1;            % 正则化参数 (\zeta_1)
H = params.H;                    % 阈值矩阵

%% 创建频率网格
% 【对应论文 Section III-C 第 2 段 (第220句)】：
% "Let {w_q = (q-1)pi/Q}_{q=1}^Q denote a grid that covers [0, pi)."
freq_grid = (0:Q-1)' * pi / Q;   % [Q x 1]

%% 构建字典矩阵F - 论文公式(18)
% 【严格对应论文公式 (18)】：
% F 矩阵将余弦基和正弦基拼接在一起，尺寸为 N x 2Q
% F = [cos(w1*0)...cos(wQ*0)  sin(w1*0)...sin(wQ*0);
%      ...
%      cos(w1*(N-1))...       sin(w1*(N-1))...]

F = zeros(N, 2*Q);
n_indices = (0:N-1)';  % 快时间索引，从0开始

% 第一列到第Q列：余弦项
for q = 1:Q
    wq = freq_grid(q);
    F(:, q) = cos(wq * n_indices);
end

% 第Q+1列到第2Q列：正弦项
for q = 1:Q
    wq = freq_grid(q);
    F(:, Q+q) = sin(wq * n_indices);
end

%% 初始化变量
% A_tilde ∈ R^(2Q×M) - 归一化的幅度矩阵 (包含论文中的 a_tilde 和 b_tilde)
A_tilde = zeros(2*Q, M);
lambda =0.0005;  % 初始lambda值，对应 \lambda = 1/\sigma

%% MM迭代 - 论文公式(20)-(21)
max_iter_mm = params.max_iter_MM;
tol_mm = params.tol_MM;

% 存储收敛历史
obj_history = zeros(max_iter_mm, 1);
lambda_history = zeros(max_iter_mm, 1);

if params.verbose
    fprintf('快速频率初始化:\n');
    fprintf('  - 频率网格点数 Q = %d\n', Q);
    fprintf('  - 最大RFI源数 Kmax = %d\n', Kmax);
    fprintf('  - 正则化参数 ζ₁ = %.2f\n', zeta1);
    fprintf('  - 开始MM迭代...\n');
end

for iter = 1:max_iter_mm
    %% MM步骤 - 计算辅助变量
    % 【对应论文公式 (21) 下方的定义】：
    % 计算 \tilde{X}_{FI}^i = Y \odot (F\tilde{A}^i - \lambda^i H)
    X_tilde = zeros(N, M);
    for m = 1:M
        X_tilde(:, m) = Y(:, m) .* (F * A_tilde(:, m) - lambda * H(:, m));
    end
    
    % 【计算 f'(X_tilde)】
    % 论文中 f(x) = -log(Φ(x))
    % 根据链式法则，导数 f'(x) = -φ(x)/Φ(x)
    % 其中 φ(x) 为标准正态PDF，Φ(x) 为标准正态CDF
    phi_X = normpdf(X_tilde);        
    Phi_X = normcdf(X_tilde);        
    
    % 避免除以零导致 NaN 的工程保护
    Phi_X(Phi_X < 1e-10) = 1e-10;
    
    f_prime = -phi_X ./ Phi_X;
    
    % 【对应论文公式 (21) 下方的定义】：
    % 辅助矩阵 \tilde{Z}_{FI}^i = Y \odot (\tilde{X}_{FI}^i - f'(\tilde{X}_{FI}^i))
    Z_tilde = Y .* (X_tilde - f_prime);
    
    %% 使用ADMM求解优化问题 - 论文公式(21)
    % 【严格对应论文公式 (21) 的优化目标】：
    % min_{A_tilde,λ} ζ₁||\tilde{A}||_{1,2} + ||F\tilde{A} - \lambda H - \tilde{Z}_{FI}^i||^2_F
    % 调用外部 ADMM 求解器进行二次罚函数优化
    [A_tilde_new, lambda_new, admm_info] = admm_solver_freq(...
        F, H, Z_tilde, zeta1, A_tilde, lambda, params);
    
    %% 计算目标函数值（用于检查收敛）
    % 【对应论文公式 (20) 的主要组成部分】
    residual = F * A_tilde_new;
    for m = 1:M
        residual(:, m) = residual(:, m) - lambda_new * H(:, m) - Z_tilde(:, m);
    end
    
    % 计算混合范数 l_1,2 
    % 论文定义 ||X||_{1,2} = \sum_{n=1}^N ||X[n,:]||_2
    l12_norm = 0;
    for row = 1:2*Q
        l12_norm = l12_norm + norm(A_tilde_new(row, :), 2);
    end
    
    obj_val = zeta1 * l12_norm + norm(residual, 'fro')^2;
    obj_history(iter) = obj_val;
    lambda_history(iter) = lambda_new;
    
    %% 检查收敛
    if iter > 1
        rel_change = abs(obj_history(iter) - obj_history(iter-1)) / ...
                     (abs(obj_history(iter-1)) + 1e-10);
        
        if mod(iter, 1) == 0  % 每次迭代都输出
            fprintf('    MM迭代 %2d: 目标值 = %.4e\n', iter, obj_val);
        end
        if rel_change < tol_mm
            if params.verbose
                fprintf('  ✓ MM收敛于迭代 %d (相对变化 = %.2e)\n', iter, rel_change);
            end
            obj_history = obj_history(1:iter);
            lambda_history = lambda_history(1:iter);
            break;
        end
    end
    
    % 更新变量供下一次迭代使用
    A_tilde = A_tilde_new;
    lambda = lambda_new;
end

if params.verbose && iter == max_iter_mm
    fprintf('  ⚠ 达到最大迭代次数 %d\n', max_iter_mm);
end

%% 从估计的A_tilde中提取频率
% 【严格对应论文 Section III-C 末尾第 235-236 句】：
% "we obtain \tilde{A} = \sqrt{\hat{A}_{FI}[1:Q,:]^2 + \hat{A}_{FI}[Q+1:2Q,:]^2}"

A_cos = A_tilde(1:Q, :);      % 余弦系数
A_sin = A_tilde(Q+1:2*Q, :);  % 正弦系数

% 计算幅度合并矩阵 (对应公式下方的 element-wise 平方和开方)
A_magnitude = sqrt(A_cos.^2 + A_sin.^2);  % [Q x M]

% 【对应论文第 237-238 句】：
% "correspond to the K_max rows of \hat{A}[2:Q,:] with the K_max largest l_1 norms"
% 这里跨 PRI (维度2) 进行 sum，正等效于计算每一行的 l_1 范数
power_spectrum = sum(A_magnitude, 2);      % [Q x 1] - 每个频率的总功率

% 排除零频率（索引1对应w=0），因为 RFI 频率已知不接近 0
power_spectrum_nonzero = power_spectrum(2:end);
freq_grid_nonzero = freq_grid(2:end);

%% 改进的峰值检测算法 (工程化亮点)
% 注释：论文只是简单指出取 l_1 范数最大的 K_max 个网格点。
% 但在离散频谱中，一个真实信号的能量会泄漏到相邻网格。
% 以下的自适应阈值和局部最大值搜索(Local Maxima)有效防止了同一个 RFI 的频谱泄漏被误判为多个 RFI 源。

% 1. 计算噪声底（排除最强的几个峰值后的中位数）
power_sorted = sort(power_spectrum_nonzero, 'descend');
if length(power_sorted) > 2*Kmax
    noise_floor = median(power_sorted(2*Kmax+1:end));
else
    noise_floor = min(power_sorted) * 0.1;
end

% 2. 自适应阈值：max(绝对阈值, 相对阈值)
max_power = max(power_spectrum_nonzero);
threshold = max(5 * noise_floor, 0.01 * max_power);

% 3. 找到所有超过阈值的峰值
candidates_above_threshold = find(power_spectrum_nonzero > threshold);

% 4. 在候选中选择局部最大值（避免同一个峰的多个网格点）
local_maxima = [];
window_size = max(1, round(Q / (10 * Kmax)));  % 局部窗口大小

for idx = candidates_above_threshold'
    start_idx = max(1, idx - window_size);
    end_idx = min(length(power_spectrum_nonzero), idx + window_size);
    local_region = power_spectrum_nonzero(start_idx:end_idx);
    
    if power_spectrum_nonzero(idx) == max(local_region)
        local_maxima = [local_maxima; idx];
    end
end

% 5. 排序并提取最终频率索引
if length(local_maxima) >= Kmax && length(local_maxima) <= 2*Kmax
    % 从局部最大值中选择功率最强的Kmax个
    [~, sort_idx] = sort(power_spectrum_nonzero(local_maxima), 'descend');
    selected_indices = local_maxima(sort_idx(1:min(Kmax, length(local_maxima))));
    
    if params.verbose
        fprintf('  ✓ 自适应峰值检测: 找到%d个候选峰，选择%d个\n', ...
            length(local_maxima), length(selected_indices));
    end
else
    % 回退到论文的原始粗暴方法：直接选择功率最大的Kmax个
    [~, sorted_indices] = sort(power_spectrum_nonzero, 'descend');
    
    if length(sorted_indices) >= Kmax
        selected_indices = sorted_indices(1:Kmax);
    else
        selected_indices = sorted_indices;
    end
end

% 获取初始频率粗估计 \hat{\omega}_K^{FI}
omega_init = freq_grid_nonzero(selected_indices);

%% 存储初始化信息
freq_init_info.A_estimate = A_tilde;
freq_init_info.A_cos = A_cos;
freq_init_info.A_sin = A_sin;
freq_init_info.lambda = lambda;
freq_init_info.freq_grid = freq_grid;
freq_init_info.power_spectrum = power_spectrum;
freq_init_info.selected_indices = selected_indices + 1;  % +1因为排除了零频率
freq_init_info.convergence.iterations = length(obj_history);
freq_init_info.convergence.obj_history = obj_history;
freq_init_info.convergence.lambda_history = lambda_history;
freq_init_info.F = F;  

%% 显示结果
if params.verbose
    fprintf('\n  初始频率估计:\n');
    fprintf(' lambda = %.2f\n',freq_init_info.lambda);
    for k = 1:length(omega_init)
        freq_mhz = omega_init(k) * params.fs / (2*pi) / 1e6;
        fprintf('    频率 %d: ω = %.4f (%.1f MHz), 功率 = %.2f\n',...
            k, omega_init(k), freq_mhz, ...
            power_spectrum(freq_init_info.selected_indices(k)));
    end
end

end % function fast_frequency_init
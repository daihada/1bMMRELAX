function [K_best, best_results, bic_history, reuse_data] = run_1bBIC(Y, H, K_range, Fs)
% RUN_1BBIC - 基于单比特贝叶斯信息准则的模型阶数 (RFI源数量) 判定算法
% 修改：增加 reuse_data 输出参数，用于向外部传递初始化结果
% 【严格对应论文 Section III-D: 1bBIC】

    [N, M] = size(Y);
    bic_values = zeros(length(K_range), 1);
    
    % 配置快速扫描参数
    % 这里的 max_iter 可以适当减小，因为 1bBIC 扫描主要是为了确定 K，
    % 只需要粗略收敛即可看出似然值的趋势，能大幅节省时间
% 配置快速扫描参数
    % 【修改 1】：增加迭代次数。在极端信噪比下，多个耦合的正弦波需要更多的 MM 迭代才能解耦收敛
    fast_opts.max_iter = 40; 
    
    % 【修改 2】：对齐高精度估计的正则化参数，防止过大的 ridge 导致 K=5 时的振幅严重萎缩
    fast_opts.ridge = 0.001;
    
    % --- [核心优化] 全局只运行一次初始化 ---
    % 【对应论文 Section III-C 及 III-D 结合部分的工程落地】
    fprintf('=== [1bBIC] 正在预计算频率初始化 ===\n');
    init_params.N = N; init_params.M = M; init_params.Q = 512;
    
    % Kmax 设为搜索范围最大值加余量 (确保能够覆盖最大候选模型阶数)
    % 论文指出 fast frequency initialization 是提取最大 L1 范数的前 K_max 个频率
    init_params.Kmax = max(max(K_range) + 5, 20);
    init_params.zeta1 = 5.0; init_params.H = H; init_params.fs = Fs;
    init_params.max_iter_MM = 15; init_params.tol_MM = 5e-3;
    init_params.admm_rho = 5.0; init_params.admm_max_iter = 50; init_params.verbose = true;
    
    % 1. 真正运行一次全局频率初始化
    [omega_init, init_info] = fast_frequency_init(Y, init_params);
    
    % 2. 封装到 options 供内部循环使用
    fast_opts.pre_init_omega = omega_init;
    fast_opts.pre_init_info = init_info;
    
    % 3. 封装到输出参数，供外部(如后续完整的信号恢复环节 test.m)直接重用
    reuse_data.pre_init_omega = omega_init;
    reuse_data.pre_init_info = init_info;
    % ------------------------------------
    
    fprintf('=== 启动 1bBIC 快速扫描 (范围: %d-%d) ===\n', min(K_range), max(K_range));

    for i = 1:length(K_range)
        k_curr = K_range(i); % 论文中的假设模型阶数 \tilde{K}
        
        % 传入带有预计算结果的 options，避免内部重复计算
        % 【对应论文第246-248句】：获取在假设阶数 \tilde{K} 下的参数估计值 \tilde{\beta}_{\tilde{K}}
        [R_est, theta, ~] = run_1bMMRELAX(Y, H, k_curr, Fs, fast_opts);
        
        % ==========================================
        % 开始严格按照论文 公式(22) 计算 1bBIC 代价函数
        % ==========================================
        
        % 提取 \lambda (即 1/\hat{\sigma})
        lambda = theta.lambda;
        
        % 计算 \Phi 内部的参数: Y[n,m] * (\hat{R}[n,m] - H[n,m]) / \hat{\sigma}
        % 巧妙利用了矩阵点乘，完美对应公式 (22) 中 \Phi 的自变量
        arg = Y .* (R_est - H) * lambda;
        
        % 计算累积分布函数 \Phi(x)
        probs = normcdf(arg);
        
        % [工程保护机制]：防止概率值为 0 导致 log(0) 报 NaN 或 Inf 错误
        probs(probs < 1e-15) = 1e-15; 
        
        % 计算负对数似然的总和
        % 对应公式 (22) 的第一部分: - \sum \sum \log(\Phi(...))
        neg_log_likelihood = -sum(sum(log(probs)));
        
        % 计算 BIC 的惩罚项 (Penalty Term)
        % 【严格对应论文公式 (22) 的第二部分】: K(3 + 2M)\log N
        % 解释：每个 RFI 源在慢时间上有 2M 个参数(M个实部，M个虚部)，
        % 再加上频率 w_k，以及全局的方差和常数项，维度与 (3+2M) 一致。
        num_params = k_curr * (3 + 2 * M);
        penalty = num_params * log(N);
        
        % 合成最终的 1bBIC 值
        % 【完全重构论文公式 (22)】
        bic_val = 2 * neg_log_likelihood + penalty;
        
        bic_values(i) = bic_val;
        fprintf('  K = %d | BIC = %.2e\n', k_curr, bic_val);
    end
    
    %% 寻找最佳 K
    % 【对应论文第251句】：
    % "The estimate \hat{K} of K is selected as the integer that minimizes the above 1bBIC cost function..."
    [min_bic, idx_best] = min(bic_values);
    K_best = K_range(idx_best);
    
    best_results = []; 
    bic_history.K = K_range;
    bic_history.BIC = bic_values;
    
    fprintf('=== 1bBIC 扫描完成: 建议 K = %d ===\n', K_best);
end
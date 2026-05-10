function [R_est_physical, theta_est, diagnostics] = run_1bMMRELAX(Y, H, K, Fs, options)
% RUN_1BMMRELAX - Optimized
% 支持传入预计算的初始化结果
% 【严格对应论文 Section III-B: 1bMMRELAX 算法核心实现】

    [N, M] = size(Y);
    t_vec = (0:N-1)';
    
    %% 1. 参数解析
    if nargin < 5
        options = struct();
    end
    
    if isfield(options, 'max_iter')
        MAX_ITER_MM_OUTER = options.max_iter;
    else
        MAX_ITER_MM_OUTER = 50; 
    end
    
    % 工程优化：引入岭回归参数 (Ridge Parameter)
    % 论文中未显式提及，但在计算最小二乘时加入极小的微扰可以防止矩阵奇异 (Singular Matrix) 导致的计算崩溃。
    if isfield(options, 'ridge')
        ridge_lambda = options.ridge;
    else
        ridge_lambda = 0.001;
    end
    
    params.verbose = false;
    if MAX_ITER_MM_OUTER > 20
        fprintf('=== Running 1bMMRELAX (K=%d, MaxIter=%d) ===\n', K, MAX_ITER_MM_OUTER);
        params.verbose = true;
    end
    
    %% 2. 初始化 (核心修改逻辑)
    % 【对应论文 Section III-C 末尾，第239-242句】：
    % 将快速频率初始化得到的估计值作为 1bMMRELAX 的起点。
    if isfield(options, 'pre_init_omega') && isfield(options, 'pre_init_info')
        if params.verbose
            fprintf('    [Info] Using pre-calculated frequency initialization.\n');
        end
        omega_init = options.pre_init_omega;
        init_info = options.pre_init_info;
    else
        if params.verbose
            fprintf('    [Info] No pre-init found, running fast_frequency_init...\n');
        end
        params.N = N; params.M = M; params.Q = 512;            
        params.Kmax = K + 2; params.zeta1 = 5.0;         
        params.H = H; params.fs = Fs; 
        params.max_iter_MM = 15; params.tol_MM = 1e-4;
        params.admm_rho = 5.0; params.admm_max_iter = 50;
        
        [omega_init, init_info] = fast_frequency_init(Y, params);
    end
    
    % 频率选取与对齐保护
    num_found = length(omega_init);
    if num_found >= K
        omega_init = omega_init(1:K);
        selected_idx = init_info.selected_indices(1:K);
    else
        pad_len = K - num_found;
        omega_init = [omega_init; rand(pad_len, 1)*pi];
        selected_idx = [init_info.selected_indices; ones(pad_len, 1)];
    end
    
    omega = omega_init;
    lambda = init_info.lambda; 
    
    Q_val = size(init_info.A_estimate, 1) / 2;
    max_idx = size(init_info.A_estimate, 1) / 2;
    selected_idx(selected_idx > max_idx) = 1; 
    
    a_tilde = init_info.A_estimate(selected_idx, :);
    b_tilde = init_info.A_estimate(Q_val + selected_idx, :);
    
    if num_found < K
        a_tilde(num_found+1:end, :) = 0;
        b_tilde(num_found+1:end, :) = 0;
    end
    
% 工程优化：防止 Lambda 初始过大导致指数溢出与梯度消失
    % 在极端恶劣信噪比下，真实的 lambda 往往在 1e-3 量级。
    if lambda > 0.005
        target_lambda = 0.0005; % 强制拉回线性激活区 (Warm Start)
        scale_ratio = target_lambda / lambda;
        lambda = target_lambda;
        a_tilde = a_tilde * scale_ratio;
        b_tilde = b_tilde * scale_ratio;
    end
    
    cost_history = [];
    
    %% 3. MM 主循环 
    % 【对应论文公式 (15) 及其外层优化】
    
    % 提前构造 R_tilde，对应论文中的 R_\tilde{\theta}
    R_tilde_curr = zeros(N, M);
    for k = 1:K
        R_tilde_curr = R_tilde_curr + ...
            (bsxfun(@times, a_tilde(k,:), cos(omega(k)*t_vec)) + ...
             bsxfun(@times, b_tilde(k,:), sin(omega(k)*t_vec)));
    end

    for iter_mm = 1:MAX_ITER_MM_OUTER
        current_ridge = ridge_lambda;
        
        % 计算 X_beta 【严格对应论文公式 (12)】：
        % X_\beta[n,m] = Y[n,m] * (R_\tilde{\theta}[n,m] - \lambda H[n,m])
        X_beta = Y .* (R_tilde_curr - lambda * H);
        
        % 计算 -f'(X_beta) 
        % 论文中 f(x) = -log(\Phi(x))，故 -f'(x) = \phi(x)/\Phi(x)
        % 这里的 mills_ratio() 巧妙地解决了除以0的溢出问题
        mills = mills_ratio(X_beta);
        
        % 构造辅助变量 \tilde{Z} 【严格对应论文公式 (15) 下方的定义】：
        % Z_{\beta^i}[n,m] = Y[n,m](X_{\beta^i}[n,m] - f'(X_{\beta^i}[n,m]))
        Z_surr = Y .* (X_beta + mills); 
        
        % 构造 Cyclic Algorithm 中的输入 V 【严格对应论文第187-188句】：
        % V = \lambda H + \tilde{Z}_{\beta^i}
        Target = lambda * H + Z_surr;
        
        % 【对应论文中的 "Cyclic Algorithm" (RELAX迭代)】
        for iter_rel = 1:5 
            for k = 1:K
                % 【RELAX 算法核心思想】：从总目标中剥离出当前第 k 个正弦波之外的其他成分
                R_comp_k = bsxfun(@times, a_tilde(k,:), cos(omega(k)*t_vec)) + ...
                           bsxfun(@times, b_tilde(k,:), sin(omega(k)*t_vec));
                R_others = R_tilde_curr - R_comp_k;
                V_k = Target - R_others; % 这就是单独针对第 k 个正弦波要逼近的目标
                
                % 【对应论文第 190-192 句】：
                % 使用 fminbnd 进行细精度的频率搜索
                search_rng = 2*pi / (2*N); % 搜索范围设定
                lb = max(0, omega(k) - search_rng);
                ub = min(pi, omega(k) + search_rng);
                
                % project_energy 计算在不同频率下的能量投影，取最大能量即等效于最小化公式(15)
                cost_fun = @(w) -project_energy(w, V_k, t_vec);
                omega(k) = fminbnd(cost_fun, lb, ub, optimset('Display','off'));
                
                % 给定频率后，用线性最小二乘法估计当前正弦波的幅度和相位 (a_tilde 和 b_tilde)
                D = [cos(omega(k)*t_vec), sin(omega(k)*t_vec)];
                % [工程优化]: 加入 ridge 参数防止 D'D 矩阵求逆时奇异
                coeffs = (D' * D + current_ridge * eye(2)) \ (D' * V_k);
                
                a_tilde(k,:) = coeffs(1,:);
                b_tilde(k,:) = coeffs(2,:);
                
                % 更新总信号
                R_tilde_curr = R_others + D * coeffs;
            end
            
            % 【严格对应论文公式 (16): \lambda 的闭式解更新】
            % \lambda_{j+1}^{i+1} = max(0, sum(H^T (R - Z)) / ||H||_2^2)
            num = sum(sum(H .* (R_tilde_curr - Z_surr)));
            den = sum(sum(H.^2));
            lambda_calc = num / den;
            
            % [工程修正] 移除写死的 0.02 下限，允许 lambda 下潜到真实的 0.001 级别
            lambda_new = max(1e-6, min(2.0, lambda_calc));
            % [工程优化] 引入衰减因子 (Damping)
            % 在非线性的 MM 迭代中，直接赋值新的 \lambda 可能导致目标函数剧烈震荡，使用一阶惯性滤波极其精妙。
            damping = 0.1; 
            lambda = damping * lambda + (1-damping) * lambda_new;
            
            % 更新迭代目标
            Target = lambda * H + Z_surr;
        end
        
        cost_history = [cost_history, lambda];
        
        if iter_mm > 50 && abs(diff(cost_history(end-1:end))) < 1e-7
            if params.verbose; fprintf('    Convergence reached at iter %d.\n', iter_mm); end
            break;
        end
    end
    
    %% 4. 输出转换
    % 【对应论文公式(11)下方的参数还原】：
    % \lambda = 1/\sigma => \sigma = 1/\lambda
    % \tilde{a} = a/\sigma => a = \tilde{a} * \sigma
    sigma_est = 1 / lambda;
    theta_est.freqs_hz = omega * Fs / (2*pi);
    theta_est.a_phys = a_tilde * sigma_est;
    theta_est.b_phys = b_tilde * sigma_est;
    theta_est.sigma = sigma_est;
    theta_est.lambda = lambda;
    diagnostics.cost_history = cost_history;
    
    % 重构真实的物理幅度 RFI 信号
    R_est_physical = zeros(N, M);
    for k = 1:K
        R_est_physical = R_est_physical + ...
            (bsxfun(@times, theta_est.a_phys(k,:), cos(omega(k)*t_vec)) + ...
             bsxfun(@times, theta_est.b_phys(k,:), sin(omega(k)*t_vec)));
    end
end

function E = project_energy(w, V, t)
    % 最小二乘的等价形式：将信号投影到新频率子空间上求能量
    D = [cos(w*t), sin(w*t)];
    proj = D' * V;
    E = sum(sum(proj.^2));
end

function m = mills_ratio(x)
    % [工程最强亮点] Mills Ratio 的渐近展开
    % 论文中需要计算 \phi(x)/\Phi(x)。
    % 当 x 是一个非常大的负数时（如 x < -10），MATLAB 的 normcdf(x) 会下溢变为 0，导致除以 0 得 NaN。
    % 这里利用数学渐近展开(-x + 1/|x|)，使计算在极端噪声/干扰下坚如磐石！
    m = zeros(size(x));
    mask_norm = x > -30;
    if any(mask_norm(:))
        m(mask_norm) = normpdf(x(mask_norm)) ./ normcdf(x(mask_norm));
    end
    mask_ext = ~mask_norm;
    if any(mask_ext(:))
        xx = x(mask_ext);
        m(mask_ext) = -xx + (1./abs(xx)); 
    end
end
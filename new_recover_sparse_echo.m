function [s_rec, gamma_est] = new_recover_sparse_echo(Y, H, R_est, lambda_fixed, pulse_shape, sensitivity_boost)
% RECOVER_SPARSE_ECHO - 稀疏雷达回波重构 (纯 Lasso 模式，严格对齐论文)
% 【严格对应论文 Section IV: RADAR ECHO SIGNAL RECOVERY】

    if nargin < 6
        sensitivity_boost = 1.0; % 保持 1.0，不使用人为放大
    end

    [N, M] = size(Y);
    
    %% 1. 构建字典 (Dictionary Matrix D)
    P = length(pulse_shape);
    D = zeros(N, N);
    pad_pulse = [pulse_shape; zeros(N-P, 1)];
    for i = 1:N
        shifted = circshift(pad_pulse, i-1);
        if i > 1; shifted(1:i-1) = 0; end
        D(:, i) = shifted;
    end
   
    
    %% 2. 初始化
    gamma_tilde = zeros(N, 1);  % 对应论文中的 \tilde{\gamma} = \gamma / \sigma
    
    lambda = lambda_fixed * sensitivity_boost;     
    
    % 【对应论文公式 (23)】: U = H - \hat{R}_{\hat{\theta}}
    U = H - R_est;
    
    % 严格使用论文的正则化参数
    zeta2 = 0.04; 
    rho = 1.0;    
    
    % 提前计算 Cholesky 分解以加速 ADMM
    A_matrix = D'*D + rho*eye(N);
    L_chol = chol(A_matrix, 'lower'); 
    L_chol_T = L_chol';
    
    fprintf('  [EchoRecovery] Stage 1: Sparse Detection (Pure Lasso, Zeta=%.2f)...\n', zeta2);

    %% 3. Stage 1: Lasso Detection (基于 MM 框架的稀疏重构)
    % 【严格对应论文公式 (24)-(25) 的纯 ADMM 求解】
    MAX_ITER_DETECT = 20;
    
    for iter = 1:MAX_ITER_DETECT
        S_tilde_exp = repmat(D * gamma_tilde, 1, M); 
        
        % 计算辅助变量
        X = Y .* (S_tilde_exp - lambda * U);
        mills = mills_ratio(X); 
        Z = Y .* (X + mills);   
        
        % 纯 Lasso 迭代
        Target_avg = mean(lambda * U + Z, 2); 
        gamma_tilde = solve_lasso_chol(Target_avg, zeta2, rho, L_chol, L_chol_T, D);
    end
    
    %% 4. 恢复物理量 (去除工程优化，保留幅度收缩与基底起伏)
    % 直接使用 Stage 1 的原始输出
    gamma_final = gamma_tilde;
    
    % 【对应论文公式 (24) 下方的参数映射】:
    % \tilde{\gamma} = \gamma / \sigma  => \gamma = \tilde{\gamma} * \sigma
    sigma = 1 / lambda; 
    gamma_est = gamma_final * sigma;
    
    % 重构最终的时域回波波形
    s_rec = D * gamma_est;
    
    max_voltage = max(abs(s_rec));
    fprintf('  [EchoRecovery] Done. Max Voltage: %.2f V\n', max_voltage);
end

% =========================================================================
% 内部辅助函数
% =========================================================================

% 【对应论文第 274 句】: "Similar to Section III-C, an ADMM solver for (25) is presented in [29]"
function gamma = solve_lasso_chol(y, lambda_reg, rho, L, Lt, D)
    max_iter = 50;
    z = zeros(size(D, 2), 1);
    u = z;
    Dt_y = D' * y;  
    threshold = lambda_reg / (1 * rho);%threshold门限越小 小山丘会更多 
    for k = 1:max_iter
        rhs = Dt_y + rho * (z - u);
        x = Lt \ (L \ rhs); 
        v = x + u;
        z = sign(v) .* max(0, abs(v) - threshold); % 软阈值操作 (Soft Thresholding)
        u = u + x - z;
    end
    gamma = z;
end

function m = mills_ratio(x)
    % 渐近展开，保护极弱信号计算不溢出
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
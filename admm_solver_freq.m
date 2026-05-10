function [A_new, lambda_new, info] = admm_solver_freq(F, H, Z, zeta1, A_init, lambda_init, params)
% ADMM_SOLVER_FREQ 求解 Group Lasso 问题 (修正版)
% 增加输出参数 info 以匹配调用需求
%
% 【严格对应论文 Section III-C 公式 (21) 的优化目标】:
% min_{A, lambda} zeta1 * ||A||_{1,2} + || F*A - lambda*H - Z ||_F^2

    [~, M] = size(Z);
    [~, twoQ] = size(F);
    Q = twoQ / 2;
    rho = params.admm_rho; % ADMM 惩罚参数 (增广拉格朗日乘子项的权重)
    max_iter = params.admm_max_iter;
    
    % 变量初始化
    A = A_init;
    lambda = lambda_init;
    U = A; % 辅助变量 (用于将非平滑的 l_1,2 范数从最小二乘中剥离出来)
    Y_dual = zeros(size(A)); % 对偶变量 (Lagrange Multiplier)
    
    % [工程极佳优化] 预计算 Cholesky 分解以加速迭代
    % 在更新 A 的步骤中，需要求解线性方程组 (2*F'*F + rho*I) * A = RHS
    % 因为 F 和 rho 都是常数，提前进行 Cholesky 分解可以将复杂度降到最低
    Matrix_LHS = 2 * (F' * F) + rho * eye(2*Q);
    L_chol = chol(Matrix_LHS, 'lower'); 
    L_chol_T = L_chol';
    
    % 记录收敛历史
    res_history = zeros(max_iter, 1);
    
    for k = 1:max_iter
        A_old = A;
        
        % --- 1. 更新 A (Primal Variable 1: 最小二乘步) ---
        % 对增广拉格朗日函数 L(A,U,Y) 关于 A 求导并令为 0，得到：
        % 2*F'^T*(F*A - lambda*H - Z) + Y_dual + rho*(A - U) = 0
        % 移项后得到代码中的 RHS
        RHS = 2 * F' * (lambda * H + Z) + rho * U - Y_dual;
        
        % 利用 Cholesky 分解极速求解 A
        A = L_chol_T \ (L_chol \ RHS);
        
        % --- 2. 更新 Lambda (Primal Variable 2) ---
        % 对 L 关于 lambda 求导并令为 0，可以得到一个闭式解 (Closed-form solution)
        % \lambda = \sum(H \odot (FA - Z)) / \sum(H^2)
        FA_minus_Z = F * A - Z;
        num = sum(sum(H .* FA_minus_Z));
        den = sum(sum(H.^2));
        lambda = max(1e-6, num / den); % [工程保护] 保证方差的倒数(lambda)永远为正
        
        % --- 3. 更新 U (Auxiliary Variable: Group Soft Thresholding 块软阈值) ---
        % 问题转化为: min_{U} zeta1 * ||U||_{1,2} + (rho/2) * ||U - (A + Y_dual/rho)||_F^2
        % 令 V = A + Y_dual / rho;
        V = A + Y_dual / rho;
        
        % 计算每一行的 L2 范数 (Row-wise Group Lasso)
        % 物理意义：把同一个频率 \omega_q 在所有慢时间 M 个 PRI 上的系数看作一个整体(Group)
        row_norms = sqrt(sum(V.^2, 2));
        
        % 软阈值算子 (Proximal Operator for l_1,2 norm): max(0, 1 - threshold/norm) * V
        threshold = zeta1 / rho;
        scale_factors = max(0, 1 - threshold ./ row_norms);
        scale_factors(isnan(scale_factors)) = 0; % [工程保护] 处理分母为 0/0 的 NaN 情况
        
        % bsxfun 将每一行的缩放因子应用到整个 V 矩阵上，实现群稀疏 (Group Sparsity)
        U = bsxfun(@times, scale_factors, V);
        
        % --- 4. 更新对偶变量 (Dual Variable Update) ---
        % 标准的 ADMM 乘子更新步：梯度上升
        Y_dual = Y_dual + rho * (A - U);
        
        % 计算残差，用于监控收敛性
        res_history(k) = norm(A - A_old, 'fro') / (norm(A_old, 'fro') + 1e-6);
    end
    
    A_new = U; % 最终输出稀疏化的辅助变量 U，因为它严格满足 l_1,2 约束
    lambda_new = lambda;
    
    % 打包调试信息 (解决报错的关键，提供了外部监控的接口)
    info.iterations = max_iter;
    info.final_residual = res_history(end);
    info.res_history = res_history;
end
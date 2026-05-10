function [Y, H, S_true, R_true, E, time_info] = new_generate_UWB_data(sim_params)
% GENERATE_UWB_DATA - 支持信号缩放的版本

    %% 1. 参数提取
    N = sim_params.N;       
    M = sim_params.M;       
    Fs = sim_params.Fs;     
    h_max = sim_params.h_max; 
    
    % 获取信号缩放因子 (默认 1.0)
    if isfield(sim_params, 'signal_scale')
        sig_scale = sim_params.signal_scale;
    else
        sig_scale = 1.0;
    end
    
    %% 2. 生成发射脉冲与雷达回波 (S)
    dt = 1/Fs;
    t_fast = (0:N-1)' * dt;
    % 【对应论文 Section V, 第295句】：
    % "The transmitted radar pulse is shaped as the first order derivative of a Gaussian pulse..."
    % 这里精确生成了高斯脉冲的一阶导数作为发射波形
    tau = 0.15e-9; 
    pulse_t = (-10:10)' * dt; 
    pulse_shape = -pulse_t/tau^2 .* exp(-pulse_t.^2/(2*tau^2));
    pulse_shape = pulse_shape / max(abs(pulse_shape)); 
    
    S_col = zeros(N, 1);
    % 模拟稀疏的目标场景 (强散射中心)
    target_locs = [30, 80, 175, 240, 360, 480];
    target_amps = [220, 250, 160, 320, 200, 220];
    target_signs = [1, -1, 1, -1, 1, 1]; 
    
    % === 应用缩放因子 ===
    target_amps = target_amps * sig_scale;
    % ==================
    % 将目标反射的脉冲叠加到单列快时间向量中
    for i = 1:length(target_locs)
        idx = target_locs(i);
        amp = target_amps(i) * target_signs(i);
        
        s_idx_start = idx - floor(length(pulse_shape)/2);
        s_idx_end = idx + floor(length(pulse_shape)/2);
        
        valid_mask = s_idx_start >= 1 & s_idx_end <= N;
        if valid_mask
             S_col(s_idx_start:s_idx_end) = S_col(s_idx_start:s_idx_end) + amp * pulse_shape;
        end
    end
    % 【对应论文公式 (4) 与 Section II.B 第108句/125句】：
    % "Assuming that the reflected signal is the same within a CPI, i.e., S[:,1] = S[:,2] = ... = S[:,M] = s"
    % 使用 repmat 将单列回波 s 复制 M 次，完美复现了 CPI 内回波不变的假设。
    S_true = repmat(S_col, 1, M);

    %% 3. 生成RFI干扰 (R)
    % 【对应论文公式 (5) 及 Section V.C 仿真部分公式 (31)】
    R_true = zeros(N, M);
    if isfield(sim_params, 'RFI_active') && sim_params.RFI_active
        freqs = sim_params.RFI_freqs; 
        amps  = sim_params.RFI_amps;  
        
        for k = 1:length(freqs)
            w_k = 2 * pi * freqs(k); 
            A_k = amps(k);
            % 【对应论文 Section V.C 第378句】：
            % "...phases varying independently (with uniform distribution between 0 and 2pi) in slow-time."
            % 这里的 rand(1, M) * 2 * pi 精确模拟了每个 RFI 源在慢时间上独立且均匀分布的随机相位 \phi_{k,m}
            phi_km = rand(1, M) * 2 * pi; 
            % 【对应论文公式 (31) 第380句】：
            % R_simulated[n,m] = \sum A_k * sin(\omega_k(n-1) + \phi_{k,m})
            sine_wave = A_k * sin(w_k * (t_fast) + phi_km); 
            R_true = R_true + sine_wave;
        end
    end

    %% 4. 生成噪声 (E)
    % 【对应论文 Section III.A 第144-145句及 Section V.A 第302句】：
    % 假设噪声为均值为0，方差为 \sigma^2 的 i.i.d. 高斯白噪声 (White Gaussian noise E)。
    sigma = sim_params.noise_sigma;
    E = sigma * randn(N, M);

    %% 5. 生成阈值矩阵 (H)
    % 【对应论文 Section II.A 第102句】：
    % "H[n,m] = -h + 2(m-1)h/(M-1), h>0"
    % linspace(-h_max, h_max, M) 完美等价于论文中阈值随慢时间(PRI)线性变化的数学定义。
    h_vec = linspace(-h_max, h_max, M); 
    H = repmat(h_vec, N, 1);            
    
    %% 6. CTBV 一位量化 (Y)
    % 【对应论文公式 (4) 第125句】：
    % Y = sign(R_{\theta} + S + E - H)
    Analog_Input = S_true + R_true + E - H;
    Y = sign(Analog_Input);
    % 【严格对应论文公式 (2) 第106-107句】：
    % 论文定义 sign(x) = 1 (当 x >= 0)； = -1 (当 x < 0)。
    % MATLAB自带的 sign(0) 会返回 0，增加这行代码完美修复了边界条件，确保完全契合论文定义。
    Y(Y==0) = 1;

    %% 7. 打包时间信息
    time_info.t_fast = t_fast;
    time_info.slow_time_idx = 1:M;
end
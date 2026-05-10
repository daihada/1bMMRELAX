function [s_DI, di_info] = digital_integration(Y, params)
% DIGITAL_INTEGRATION - 数字积分方法 (DI Method)
%
% 此函数实现简单的数字积分方法，用于从符号测量恢复雷达回波信号。
% 对应论文 Section II-A 和公式(3)
%
% 这是一个基准方法，用于与提出的RFI抑制算法进行性能对比。
% DI方法假设没有干扰或干扰很弱，通过对所有PRI的符号测量求平均来恢复信号。
%
% Syntax:
%   [s_DI, di_info] = digital_integration(Y, params)
%
% Inputs:
%   Y      - 符号测量矩阵 [N x M]，元素为±1
%   params - 参数结构体（来自config_parameters.m）
%            需要的字段：
%            - N: 快时间采样数
%            - M: 慢时间采样数
%            - h: 阈值最大值
%
% Outputs:
%   s_DI    - 恢复的雷达回波向量 [N x 1]
%   di_info - 包含DI方法信息的结构体
%             .method: 方法名称
%             .delta_h: 阈值步长
%             .integration_result: 积分中间结果
%
% Reference:
%   Paper Section II-A, Equation (3):
%   ŝ_DI[n] = [Δh * Σ(m=1 to M) 1/2(Y[n,m] + 1)] - h - Δh
%   where Δh = 2h/(M-1)
%
% Notes:
%   - DI方法假设反射信号在CPI内保持不变
%   - 这是一个简单的平均方法，对强RFI不鲁棒
%   - 论文指出："cannot provide satisfactory performance in the case 
%     of strong RFI"
%
% Example:
%   params = config_parameters();
%   % ... 生成Y ...
%   [s_DI, info] = digital_integration(Y, params);
%   figure; plot(s_DI); title('DI方法恢复的信号');
%
% Author: Based on Zhang et al., "RFI Mitigation for One-bit UWB Radar Systems"
% Date: 2024

%% 参数验证
assert(all(size(Y) == [params.N, params.M]), ...
    '符号测量矩阵Y的大小必须是N×M');
assert(all(Y(:) == 1 | Y(:) == -1), ...
    '符号测量矩阵Y的元素必须是±1');

%% 提取参数
N = params.N;    % 快时间采样数
M = params.M;    % 慢时间采样数（PRIs数量）
h = params.h;    % 阈值最大值

%% 计算阈值步长
% 论文公式(3): Δh = 2h/(M-1)
delta_h = 2 * h / (M - 1);

%% 数字积分 - 论文公式(3)
% ŝ_DI[n] = [Δh * Σ(m=1 to M) 1/2(Y[n,m] + 1)] - h - Δh
%
% 解释：
% 1. (Y[n,m] + 1)/2 将 {-1,+1} 转换为 {0,1}
% 2. 对所有M个PRI求和，得到值在[0,M]范围内
% 3. 乘以Δh进行缩放
% 4. 减去偏置 (h + Δh)

% 步骤1：将±1转换为0/1
Y_binary = (Y + 1) / 2;  % {-1,+1} -> {0,1}

% 步骤2：沿慢时间维度求和（对每个快时间点）
integration_sum = sum(Y_binary, 2);  % [N x 1]，范围[0, M]

% 步骤3：应用DI公式
s_DI = delta_h * integration_sum - h - delta_h;

% 确保输出是列向量
s_DI = s_DI(:);

%% 存储DI信息
di_info.method = 'Digital Integration (DI)';
di_info.delta_h = delta_h;
di_info.integration_sum = integration_sum;
di_info.h = h;
di_info.M = M;

% 统计信息
di_info.mean_value = mean(s_DI);
di_info.max_value = max(s_DI);
di_info.min_value = min(s_DI);
di_info.std_value = std(s_DI);
di_info.energy = norm(s_DI)^2;

%% 显示DI信息（可选）
if params.verbose
    fprintf('数字积分(DI)方法完成:\n');
    fprintf('  - 输入: 符号测量矩阵 %d × %d\n', N, M);
    fprintf('  - 输出: 恢复信号向量 %d × 1\n', N);
    fprintf('  - 阈值步长 Δh: %.4f\n', delta_h);
    fprintf('  - 最大阈值 h: %.2f\n', h);
    fprintf('\n  恢复信号统计:\n');
    fprintf('    - 均值: %.2f\n', di_info.mean_value);
    fprintf('    - 最大值: %.2f\n', di_info.max_value);
    fprintf('    - 最小值: %.2f\n', di_info.min_value);
    fprintf('    - 标准差: %.2f\n', di_info.std_value);
    fprintf('    - 能量: %.2f\n', di_info.energy);
end

end % function digital_integration
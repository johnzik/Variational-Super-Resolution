% --- Giannis Zikos, 58906 ---
% --- November, 2026 ---
clc;
clear;

% --- Load a color image ---
s = 2; % Scale factor for Super-Resolution (2x upscale)

filepath = '../datasets/smallerDiv2k/89.jpg';
original_img = double(imread(filepath)) / 255;
[~, original_name, ~] = fileparts(filepath);
noise_var = 0.01;
img = degrade_image(filepath, s, noise_var);

% --- Parameters Initialization ---
sgm1 = 1/8;                                 % Gradient Dual Step Size - p
sgm2 = 1.0;                                 % Data Dual Step Size - q
tau = 0.99 / (sgm1 * 8 + sgm2 / (s^2));     % Primal Step Size (tau * (8*sgm1 + sgm2/s^2) < 1)
max_iter = 200;                             % Adequate iterations for convergence
lamda = 0.04;                               % TV / Huber regularization weight (lamda = 0.035-0.045 for noise_var = 0.01)
alpha = 0.04;                               % Huber-TV threshold (smooths small gradients, prevents staircasing)
tol = 1e-5;                                 % Convergence tolerance

[rows, cols, channels] = size(img);
if channels ~= 3
    error('Input image must be a color image (RGB).');
end

% Calculate High-Res dimensions
HR_rows = rows * s;
HR_cols = cols * s;

% Initialize Chambolle-Pock variables 
p = zeros(HR_rows, HR_cols, 2, 3);
q = zeros(rows, cols, 3);

% Initialize x with a basic bicubic upscale
x = imresize(img, s, 'bicubic');
x_bar = x;

% --- Plot and Compare ---
fig_main = figure('Name', 'Color Variational Super Resolution - Huber Chambolle-Pock', 'NumberTitle', 'off');
subplot(2,2,1); imshow(original_img); title('Original High-Res Image');
subplot(2,2,2); imshow(img); title('Original Noisy Image');
subplot(2,2,3); imshow(x); title('Calculated Upscaled and Denoised Image');
drawnow;

% --- Main Loop ---
for i = 1:max_iter
    disp(['Iteration: ', num2str(i)]);
    x_old = x;
    
    % Step 1: Dual Ascent for p across RGB channels
    for c = 1:3
        p(:,:,:,c) = p(:,:,:,c) + sgm1 * opD(x_bar(:,:,c), HR_rows, HR_cols);
    end
    
    % --- Huber-TV Resolvent Projection Step ---
    % Divide by (1 + sgm1 * alpha) to implement the Huber proximal contraction
    p_scaled = p / (1 + sgm1 * alpha);
    spatial_sq = p_scaled(:,:,1,:).^2 + p_scaled(:,:,2,:).^2;
    mag_p = sqrt(sum(spatial_sq, 4));           % Coupled norm across spatial components and RGB channels
    mag_p_rep = repmat(mag_p, [1, 1, 2, 3]);
    
    % Project onto L2 ball of radius lambda
    p = p_scaled ./ max(1, mag_p_rep / lamda);
    
    % Steps 2 & 3: Data Dual Update (q) and Primal Descent Update (x)
    for c2 = 1:3
        % Dual update for data fidelity
        q(:,:,c2) = (q(:,:,c2) + sgm2 * (opA(x_bar(:,:,c2), s) - img(:,:,c2))) / (1 + sgm2);
        
        % Primal update (Mean-curvature diffusion + Adjoint upsampled data pull)
        x(:,:,c2) = x(:,:,c2) - tau * (opDadj(p(:,:,:,c2), HR_rows, HR_cols) + opAadj(q(:,:,c2), s));
        
        % Step 4: Momentum Extrapolation for phase-lag cancellation
        x_bar(:,:,c2) = 2 * x(:,:,c2) - x_old(:,:,c2);
    end
    
    % Project onto physical image range [0, 1]
    x = max(0, min(1, x));
    
    % Convergence check
    relative_change = norm(x(:) - x_old(:)) / norm(x_old(:));
    if relative_change < tol
        disp(['Converged early at iteration: ', num2str(i)]);
        break;
    end
    
    % Plot updates periodically
    if mod(i, 5) == 0 || i == max_iter
        figure(fig_main);
        subplot(2,2,3); imshow(x); title(['Calculated Upscale (Iter: ', num2str(i), ')']); 
        drawnow;
    end
end

% --- Save unique output ---
baseResultDir = '../results/Results_VarSuperRes_ChambollePock';
imageSpecificDir = fullfile(baseResultDir, original_name);
if ~exist(imageSpecificDir, 'dir')
    mkdir(imageSpecificDir);
end

timestamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
new_filename = sprintf('upscaledChambollePock_%s_s%dx_iter%d_lamda%g_var%g_%s.png', ...
                       original_name, s, i, lamda, noise_var, timestamp);
full_save_path = fullfile(imageSpecificDir, new_filename);
imwrite(x, full_save_path);

disp('Done');

% --- Operator Functions ---

% Forward Difference Operator D
function div_out = opD(x, rows, cols)
    div_out = zeros(rows, cols, 2);
    div_out(:, 1:cols-1, 1) = x(:, 2:cols) - x(:, 1:cols-1);
    div_out(1:rows-1, :, 2) = x(2:rows, :) - x(1:rows-1, :);
end

% Adjoint Difference Operator Dadj[cite: 6]
function Dadj_out = opDadj(v, rows, cols)
    v_horiz = v(:, :, 1);
    v_vert = v(:, :, 2);
    
    div_horz = zeros(rows, cols);
    div_vert = zeros(rows, cols);
    
    div_horz(:, 1) = -v_horiz(:, 1);                                      
    div_horz(:, 2:cols-1) = v_horiz(:, 1:cols-2) - v_horiz(:, 2:cols-1);    
    div_horz(:, cols) = v_horiz(:, cols-1);                                 
    
    div_vert(1, :) = -v_vert(1, :);                                        
    div_vert(2:rows-1, :) = v_vert(1:rows-2, :) - v_vert(2:rows-1, :);    
    div_vert(rows, :) = v_vert(rows-1, :);                                  
    
    Dadj_out = div_horz + div_vert;
end

% Downscaling Operator A (High-Res to Low-Res)
function y_low = opA(x, s)
    [rows, cols] = size(x);
    Row_Op = kron(speye(rows/s), ones(1, s) / s);
    Col_Op = kron(speye(cols/s), ones(1, s) / s);
    y_low = Row_Op * x * Col_Op';
end

% Adjoint Upsampling Operator A* (Low-Res to High-Res)
function x_up = opAadj(y, s)
    x_up = repelem(y, s, s) / (s^2);
end
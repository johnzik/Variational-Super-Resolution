% --- Giannis Zikos, 58906 ---
% --- July, 2026 ---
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
[rows, cols, channels] = size(img);
if channels ~= 3
    error('Input image must be a color image (RGB).');
end

% Calculate High-Res dimensions
HR_rows = rows * s;
HR_cols = cols * s;

% Initialize the High-Res variables 
x = zeros(HR_rows, HR_cols, 3); 
u = zeros(HR_rows, HR_cols, 2, 3);
v = zeros(HR_rows, HR_cols, 2, 3, 3);

% Initialize x with a basic bicubic upscale of the noisy input as a starting guess
x = imresize(img, s, 'bicubic');

% Condat's Split Algorithm Parameters (Algorithm 3, Condat 2017)
mi = 1.0;                           % Augmented Lagrangian penalty parameter (mu)[cite: 11]
tau = 0.99 / (8 + mi / (s^2));      % Step size bound: ||D||^2 <= 8, ||A||^2 <= 1/s^2[cite: 11]
gamma = 0.99 / 3;                   % Dual step size: ||C||^2 <= 3[cite: 11]
lamda = 0.025;                       % Regularization parameter for TVp (calibrated for noise_var = 0.01)[cite: 11]

% Execution Parameters
tol = 1e-3;                         % Convergence tolerance[cite: 6]
max_iter = 40;                     % Iterations required for sub-grid consensus[cite: 5, 11]

% --- Plot and Compare ---
fig_main = figure('Name', 'Color Variational Super Resolution - Condat ADMM', 'NumberTitle', 'off');
subplot(2,2,1); imshow(original_img); title('Original High-Res Image');
subplot(2,2,2); imshow(img); title('Original Noisy Image');
subplot(2,2,3); imshow(x); title('Initial Guess (Bicubic)');
drawnow;

% --- ADMM Split Variable Loop ---
for i = 1:max_iter
    disp(['Iteration: ', num2str(i)]);
    x_old = x;
    
    % Loop for each RGB channel
    for c = 1:3
        xc = x(:,:,c);
        uc = u(:,:,:,c);
        vc = v(:,:,:,:,c);
        img_c = img(:,:,c);
        
        % --- Step 1: Update High-Res guess x ---
        Constraint = opD(xc, HR_rows, HR_cols) + opC(vc, HR_rows, HR_cols) + mi * uc;
        x(:,:,c) = xc ...
             - tau * opDadj(Constraint, HR_rows, HR_cols) ...
             - tau * mi * opAadj(opA(xc, s) - img_c, s);
        
        % --- Step 2: Update Gradient Field v ---
        Constraint1 = opD(x(:,:,c), HR_rows, HR_cols) + opC(vc, HR_rows, HR_cols) + mi * uc;
        vt = vc - gamma * opCadj(Constraint1, HR_rows, HR_cols);
        
        % Isotropic proximal shrinkage across spatial directions (dimension 3)[cite: 11]
        mag_vt = sqrt(vt(:,:,1,:).^2 + vt(:,:,2,:).^2); % Size: [HR_rows, HR_cols, 1, 3][cite: 11]
        mag_vt_rep = repmat(mag_vt, [1, 1, 2, 1]);      % Size: [HR_rows, HR_cols, 2, 3][cite: 11]
        v(:,:,:,:,c) = vt - (vt ./ max(mag_vt_rep / (gamma * mi * lamda), 1));
        
        % --- Step 3: Update Dual Variable u ---
        tmp_opC = opC(v(:,:,:,:,c), HR_rows, HR_cols);
        u(:,:,:,c) = uc + (opD(x(:,:,c), HR_rows, HR_cols) + tmp_opC) / mi;
    end
    
    % Projection to physical intensity range [0, 1][cite: 6]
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
baseResultDir = '../results/Results_VarSuperRes_CondatSplitADMM';
imageSpecificDir = fullfile(baseResultDir, original_name);
if ~exist(imageSpecificDir, 'dir')
    mkdir(imageSpecificDir);
end

timestamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
new_filename = sprintf('upscaledCondatADMM_%s_s%dx_iter%d_lamda%g_%s.png', original_name, s, i, lamda, timestamp);
full_save_path = fullfile(imageSpecificDir, new_filename);
imwrite(x, full_save_path);

disp('Done');

% --- Operator Functions ---

% Forward Difference Operator D (Image -> Gradient field [rows, cols, 2])
function div_out = opD(x, rows, cols)
    div_out = zeros(rows, cols, 2);
    div_out(:, 1:cols-1, 1) = x(:, 2:cols) - x(:, 1:cols-1);
    div_out(1:rows-1, :, 2) = x(2:rows, :) - x(1:rows-1, :);
end

% Adjoint Difference Operator Dadj (Gradient field [rows, cols, 2] -> Image [rows, cols])[cite: 6]
function Dadj_out = opDadj(v, rows, cols)
    v_horiz = v(:, :, 1);
    v_vert  = v(:, :, 2);
    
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

% Adjoint Interpolation Operator L* (Standard gradient [rows, cols, 2] -> Dense subgrid [rows, cols, 2, 3])[cite: 11]
function Ly = opLadj(y, rows, cols)
    Ly = zeros(rows, cols, 2, 3);
    
    y1 = y(:,:,1);
    y2 = y(:,:,2);
    
    % Vertical Sub-Grid (Layer 1)
    Ly(:,:,1,1) = y1;
    temp_y2 = zeros(rows, cols);
    temp_y2(1:end-1, 2:end) = y2(1:end-1, 2:end) ...
                            + y2(2:end,   2:end) ...
                            + y2(1:end-1, 1:end-1) ...
                            + y2(2:end,   1:end-1);
    Ly(:,:,2,1) = 0.25 * temp_y2;
    
    % Horizontal Sub-Grid (Layer 2)
    Ly(:,:,2,2) = y2;
    temp_y1 = zeros(rows, cols);
    temp_y1(2:end, 1:end-1) = y1(2:end,   1:end-1) ...
                            + y1(2:end,   2:end) ...
                            + y1(1:end-1, 1:end-1) ...
                            + y1(1:end-1, 2:end);
    Ly(:,:,1,2) = 0.25 * temp_y1;
    
    % Central/Diagonal Sub-Grid (Layer 3)
    temp_c1 = zeros(rows, cols);
    temp_c1(1:end-1, :) = y1(1:end-1, :) + y1(2:end, :);
    Ly(:,:,1,3) = 0.5 * temp_c1;
    
    temp_c2 = zeros(rows, cols);
    temp_c2(:, 1:end-1) = y2(:, 1:end-1) + y2(:, 2:end);
    Ly(:,:,2,3) = 0.5 * temp_c2;
end

% Interpolation Operator L (Dense subgrid [rows, cols, 2, 3] -> Standard gradient [rows, cols, 2])[cite: 11]
function Lv = opL(v, rows, cols)
    v_ud = v(:,:,:,1);
    v_lr = v(:,:,:,2);
    v_c  = v(:,:,:,3);
    
    Lv = zeros(rows, cols, 2);
    
    % Map Vertical Sub-Grid
    Lv(:,:,1) = Lv(:,:,1) + v_ud(:,:,1);
    temp_v2 = zeros(rows, cols);
    temp_v2(2:end, 1:end-1) = v_ud(2:end,   1:end-1, 2) ...
                            + v_ud(1:end-1, 1:end-1, 2) ...
                            + v_ud(2:end,   2:end,   2) ...
                            + v_ud(1:end-1, 2:end,   2);
    Lv(:,:,2) = Lv(:,:,2) + 0.25 * temp_v2;
    
    % Map Horizontal Sub-Grid
    Lv(:,:,2) = Lv(:,:,2) + v_lr(:,:,2);
    temp_v1 = zeros(rows, cols);
    temp_v1(1:end-1, 2:end) = v_lr(1:end-1, 2:end,   1) ...
                            + v_lr(1:end-1, 1:end-1, 1) ...
                            + v_lr(2:end,   2:end,   1) ...
                            + v_lr(2:end,   1:end-1, 1);
    Lv(:,:,1) = Lv(:,:,1) + 0.25 * temp_v1;
    
    % Map Central Sub-Grid
    temp_c1 = zeros(rows, cols);
    temp_c1(2:end, :) = v_c(2:end, :, 1) + v_c(1:end-1, :, 1);
    Lv(:,:,1) = Lv(:,:,1) + 0.5 * temp_c1;
    
    temp_c2 = zeros(rows, cols);
    temp_c2(:, 2:end) = v_c(:, 2:end, 2) + v_c(:, 1:end-1, 2);
    Lv(:,:,2) = Lv(:,:,2) + 0.5 * temp_c2;
end

% Constraint Operator C = -L* (Takes 4D tensor -> returns 3D gradient)[cite: 5, 11]
function C_v = opC(v, rows, cols)
    C_v = -opL(v, rows, cols);
end

% Adjoint Constraint Operator C* = -L (Takes 3D gradient -> returns 4D tensor)[cite: 5, 11]
function Cst_y = opCadj(y, rows, cols)
    Cst_y = -opLadj(y, rows, cols);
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
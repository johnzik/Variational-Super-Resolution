% --- Giannis Zikos, 58906 ---
% --- July, 2026 ---
clc;
clear;

disp('Running VarSuperRes_ChambollePock ...');

% --- Load a color image ---
s = 2; % Scale factor for Super-Resolution (2x upscale)

% img = double(imread('../datasets/balloons_noisy.png')) / 255; 
filepath = '../datasets/smallerDiv2k/284.jpg';
original_img = double(imread(filepath)) / 255;
[~, original_name, ~] = fileparts(filepath);
noise_var = 0.01;
img = degrade_image(filepath, s, noise_var);
% img = degrade_image_v2(filepath, s, noise_var);

% --- Parameters Initialization ---
sgm1 = 1/8;                         % Gradient Dual Step Size - p
sgm2 = 1;                           % Data Dual Step Size - q
tau = 0.99/(sgm1*8 + sgm2);         % Image Step Size
max_iter = 100;                      % Max main loop iterations
lamda = 0.01;                        % Lagrange Quotient ë
tol = 10^-5;                        % Convergence tolerance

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

% Initialize x with a basic bicubic upscale of the noisy input as a starting guess
x = imresize(img, s, 'bicubic');
% x = imresize(img, s, 'nearest');
x_bar = x;

% --- Plot and Compare ---

fig_main = figure('Name', 'Color Variational Super Resolution', 'NumberTitle', 'off');
subplot(2,2,1); imshow(original_img); title('Original High-Res Image');
subplot(2,2,2); imshow(img); title('Original Noisy Image');
subplot(2,2,3); imshow(x); title('Calculated Upscaled and Denoised Image');
drawnow;

% --- Main Loop ---

% Loop until convergence or max iterations
for i = 1:max_iter
    disp(['Iteration: ', num2str(i)]);
     
    x_old = x;
    
%     % Loop for each RGB channel
%     for c1 = 1:3
%         % Step 1: Dual Updates (Maximize)
%         p(:,:,:,c1) = p(:,:,:,c1) + sgm1*opD(x_bar(:,:,c1), HR_rows, HR_cols);     
%     end

    % Step 1: Dual Updates (Maximize)
    p(:,:,:,1) = p(:,:,:,1) + sgm1*opD(x_bar(:,:,1), HR_rows, HR_cols);
    p(:,:,:,2) = p(:,:,:,2) + sgm1*opD(x_bar(:,:,2), HR_rows, HR_cols);
    p(:,:,:,3) = p(:,:,:,3) + sgm1*opD(x_bar(:,:,3), HR_rows, HR_cols);
    
    % Update Joint Magnitude for p 
    spatial_sq = p(:,:,1,:).^2 + p(:,:,2,:).^2; % Size: [rows, cols, 1, 3]
    mag_p = sqrt(sum(spatial_sq, 4));           % Size: [rows, cols]
    
    % Replicate the 2D magnitude to match the 4D size of p for division
    mag_p_rep = repmat(mag_p, [1, 1, 2, 3]);
    
    % Apply the L2 ball projection budget (lambda) directly to p
    p = p ./ max(1, mag_p_rep / lamda);
    
    for c2 = 1:3
        % Step 1:
        q(:,:,c2) = ( q(:,:,c2) + sgm2*( opA(x_bar(:,:,c2), s) - img(:,:,c2) ) ) / (1+sgm2);
        
        %Step 2: Primal Update (Minimize)
        x(:,:,c2) = x(:,:,c2) - tau*( opDadj(p(:,:,:,c2), HR_rows, HR_cols) + opAadj(q(:,:,c2), s) );
        
        % Step 3: Extrapolation for next loop
        x_bar(:,:,c2) = 2*x(:,:,c2) - x_old(:,:,c2);
    end
    
%     x = max(0, min(1, x));
    
    % Convergence check
    relative_change = norm(x(:) - x_old(:)) / norm(x_old(:));
    if relative_change < tol
        disp(['Converged early at iteration: ', num2str(i)]);
        break;
    end
    
    % Plot updates
    figure(fig_main);
    subplot(2,2,3); imshow(x); title(['Calculated Upscale (Iter: ', num2str(i), ')']); 
    drawnow;
end

% --- Save unique output ---

baseResultDir = '../results/Results_VarSuperRes_ChambollePock';

% Construct the new dynamic folder path for this specific image
imageSpecificDir = fullfile(baseResultDir, original_name);

% Create the folder if it doesn't already exist
if ~exist(imageSpecificDir, 'dir')
    mkdir(imageSpecificDir);
end

timestamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
new_filename = sprintf('upscaledChambollePock_%s_s%dx_iter%g_lamda%g_var%g_%s.png', original_name, s, i, lamda, noise_var, timestamp);
% full_save_path = fullfile('../results/Results_VarSuperRes_ChambollePock/', new_filename);
full_save_path = fullfile(imageSpecificDir, new_filename);
imwrite(x, full_save_path);

disp('Done');

% --- Operator Functions ---

% Forward Difference Operator D
function div_out = opD(x, rows, cols)
    % Input 'x' is the image whose divergence we want to calculate [rows, cols, ~]
    % Ouput 'div_out' is the forward differences of the input 'x' [rows, cols, 2]

    % Initialize output variable -> 3D tensor
    div_out = zeros(rows, cols, 2);
    
    % Horizontal component
%     div_out(:, 1, 1) = x(:, 1);
%     div_out(:, cols, 1) = -x(:, cols-1);
%     div_out(:, 2:cols-1, 1) = x(:, 2:cols-1) - x(:, 1:cols-2);
    div_out(:, 1:cols-1, 1) = x(:, 2:cols) - x(:, 1:cols-1);
    
    % Vertical Component
%     div_out(1, :, 2) = div_out(1, :, 2) + x(1, :);
%     div_out(rows, :, 2) = div_out(rows, :, 2) + x(rows-1, :);
%     div_out(2:rows-1, :, 2) = div_out(2:rows-1, :, 2) + (x(2:rows-1, :) - x(1:rows-2, :));
    div_out(1:rows-1, :, 2) = x(2:rows, :) - x(1:rows-1, :);
end

% Adjoint Difference Operator Dadj
function Dadj_out = opDadj(v, rows, cols)
    % Input 'v' is the gradient field [rows, cols, 2]
    % Ouput 'Dadj_out' is the adjoint differences of the input 'v' [rows, cols]

    % Extract the Horizontal and Vertical fields
    v_horiz = v(:, :, 1); % Horizontal gradients
    v_vert = v(:, :, 2);  % Vertical gradients
    
    % Initialize the output matrices
    div_horz = zeros(rows, cols);
    div_vert = zeros(rows, cols);
    
    % Adjoint of Horizontal Differences 
    div_horz(:, 1) = -v_horiz(:, 1);                                      
    div_horz(:, 2:cols-1) = v_horiz(:, 1:cols-2) - v_horiz(:, 2:cols-1);    
    div_horz(:, cols) = v_horiz(:, cols-1);                                 
    
    % Adjoint of Vertical Differences
    div_vert(1, :) = -v_vert(1, :);                                        
    div_vert(2:rows-1, :) = v_vert(1:rows-2, :) - v_vert(2:rows-1, :);    
    div_vert(rows, :) = v_vert(rows-1, :);                                  
    
    % The total adjoint D* is the sum of the two orthogonal parts
    Dadj_out = div_horz + div_vert;
end

% Downscaling Operator A (High-Res to Low-Res)
function y_low = opA(x, s)
    % Input 'x' is a 2D High-Res image channel
    % 's' is the integer scale factor
    
    [rows, cols] = size(x);
    
    % Create sparse 1D block-averaging matrices
    Row_Op = kron(speye(rows/s), ones(1, s) / s);
    Col_Op = kron(speye(cols/s), ones(1, s) / s);
    
    y_low = Row_Op * x * Col_Op';
end

% Adjoint Upsampling Operator A* (Low-Res to High-Res)
function x_up = opAadj(y, s)
    % Input 'y' is a 2D Low-Res image channel
    % 's' is the integer scale factor
    
    % Replicate each pixel into an s x s block and apply the 1/(s^2) adjoint weight
    x_up = repelem(y, s, s) / (s^2);
end
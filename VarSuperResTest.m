% --- Giannis Zikos, 58906 ---
% --- July, 2026 ---
clc;
clear;

% --- Load a color image ---
img = double(imread('balloons_noisy.png')) / 255; 

% --- Parameters Initialization ---
[rows, cols, channels] = size(img);
if channels ~= 3
    error('Input image must be a color image (RGB).');
end

s = 2; % Scale factor for Super-Resolution (2x upscale)

% Calculate High-Res dimensions
HR_rows = rows * s;
HR_cols = cols * s;

% Initialize the High-Res variables 
x = zeros(HR_rows, HR_cols, 3); 
u = zeros(HR_rows, HR_cols, 2, 3);
v = zeros(HR_rows, HR_cols, 2, 3, 3);

% Initialize x with a basic bicubic upscale of the noisy input as a starting guess
x = imresize(img, s, 'bicubic');

% Condat's Split Algorithm Parameters
mi = 1;                 % Penalty
tau = 0.99/(8+mi);      % Image Step Size
gamma = 0.99/3;         % Gradient Step Size
lamda = 0.1;            % Lagrange multiplier for TVp

% Execution Parameters
tol = 10^-3;       % Convergence tolerance 
max_iter = 100;     % Max iterations if it doesn't converge

% --- Plot and Compare ---

figure('Name', 'Color Variational Super Resolution', 'NumberTitle', 'off');
subplot(1,2,1); imshow(img); title('Original Noisy Image');
subplot(1,2,2); imshow(x); title('Calculated Upscaled and Denoised Image');
drawnow

% --- ADMM Split Variable Loop ---

% Loop until convergence or max iterations
for i = 1:max_iter
    disp(['Iteration: ', num2str(i)]);
    % Loop for each RGB channel
    for c = 1:3
        disp(['   Channel: ', num2str(c)]);
        xc = x(:,:,c);
        uc = u(:,:,:,c);
        vc = v(:,:,:,:,c);
        img_c = img(:,:,c);
        
%         % --- Update High-Res guess x ---
%         Constraint = opD(xc, HR_rows, HR_cols) + opC(vc, HR_rows, HR_cols) + mi*uc;
%         x(:,:,c) = xc ...
%                    - tau * opDadj(Constraint, HR_rows, HR_cols) ...
%                    - tau * mi * opAadj(opA(xc, s) - img_c, s);
%         
%         % --- Update Gradient Field v ---
%         vt = vc - gamma * opCadj(Constraint, HR_rows, HR_cols);
%         v(:,:,:,:,c) = vt - (vt ./ max(abs(vt) / (gamma * mi * lamda), 1));
%         
%         % --- Update Dual Variable u ---
%         % Fixed indexing: opC correctly outputs a 3D tensor [rows, cols, 2]
%         tmp_opC = opC(vc, HR_rows, HR_cols);
%         u(:,:,:,c) = uc + (opD(xc, HR_rows, HR_cols) + tmp_opC) / mi;

        % --- 1. Update High-Res guess x ---
        % Calculate constraint using the old x^(i) (which is xc)
        Constraint_x = opD(xc, HR_rows, HR_cols) + opC(vc, HR_rows, HR_cols) + mi*uc;
        x(:,:,c) = xc - tau * opDadj(Constraint_x, HR_rows, HR_cols) - tau * mi * opAadj(opA(xc, s) - img_c, s);

        % --- 2. Update Gradient Field v ---
        % Recalculate constraint using the NEW x^(i+1)
        Constraint_v = opD(x(:,:,c), HR_rows, HR_cols) + opC(vc, HR_rows, HR_cols) + mi*uc;
        vt = vc - gamma * opCadj(Constraint_v, HR_rows, HR_cols);

        % Calculate the Isotropic 2-norm across the X and Y gradient dimensions (Dimension 3)
        mag_vt = sqrt(vt(:,:,1,:).^2 + vt(:,:,2,:).^2);
        mag_vt_rep = cat(3, mag_vt, mag_vt); % Duplicate to match the 2 gradient channels

        v(:,:,:,:,c) = vt - (vt ./ max(mag_vt_rep / (gamma * mi * lamda), 1));

        % --- 3. Update Dual Variable u ---
        % Use the newly updated v
        tmp_opC = opC(v(:,:,:,:,c), HR_rows, HR_cols);
        u(:,:,:,c) = uc + (opD(x(:,:,c), HR_rows, HR_cols) + tmp_opC) / mi;
    end
    % Plot update
    subplot(1,2,2); imshow(x); title('Calculated Upscaled and Denoised Image');
    drawnow
end

disp('Done');

% --- Operator Functions ---

% Forward Difference Operator D
function div_out = opD(x, rows, cols)
    % Input 'x' is the image whose divergence we want to calculate [rows, cols, ~]
    % Ouput 'div_out' is the forward differences of the input 'x' [rows, cols, 2]

    % Initialize output variable -> 3D tensor
    div_out = zeros(rows, cols, 2);
    
    % Horizontal component
    div_out(:, 1:cols-1, 1) = x(:, 2:cols) - x(:, 1:cols-1);
    
    % Vertical Component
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

% Adjoint Interpolation Operator L*
function Ly = opLadj(y, rows, cols)
    % Input 'y' is the standard gradient field [rows, cols, 2]
    % Output 'Ly' is the dense sub-pixel field [rows, cols, 2, 3]
    
    Ly = zeros(rows, cols, 2, 3);
    
    y1 = y(:,:,1); % Horizontal crude gradients
    y2 = y(:,:,2); % Vertical crude gradients
    
    % Vertical Sub-Grid (Layer 1)
    Ly(:,:,1,1) = y1;
    
    % Average y2 over a 2x2 backward-shifted block
    temp_y2 = zeros(rows, cols);
    temp_y2(1:end-1, 2:end) = y2(1:end-1, 2:end) ...
                            + y2(2:end,   2:end) ...
                            + y2(1:end-1, 1:end-1) ...
                            + y2(2:end,   1:end-1);
    Ly(:,:,2,1) = 0.25 * temp_y2;
    
    % Horizontal Sub-Grid (Layer 2)
    Ly(:,:,2,2) = y2;
    
    % Average y1 over a 2x2 downward-shifted block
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

% Interpolation Operator L
function Lv = opL(v, rows, cols)
    % Input 'v' is the dense sub-pixel field [rows, cols, 2, 3]
    % Output 'Lv' is the standard gradient field [rows, cols, 2]
    
    % Extract the 3 sub-grids
    v_ud = v(:,:,:,1); % Vertical Sub-grid
    v_lr = v(:,:,:,2); % Horizontal Sub-grid
    v_c  = v(:,:,:,3); % Central Sub-grid
    
    Lv = zeros(rows, cols, 2);
    
    % Map Vertical Sub-Grid
    Lv(:,:,1) = Lv(:,:,1) + v_ud(:,:,1);
    
    % Shift 2x2 blocks forward for v_ud(2)
    temp_v2 = zeros(rows, cols);
    temp_v2(2:end, 1:end-1) = v_ud(2:end,   1:end-1, 2) ...
                            + v_ud(1:end-1, 1:end-1, 2) ...
                            + v_ud(2:end,   2:end,   2) ...
                            + v_ud(1:end-1, 2:end,   2);
    Lv(:,:,2) = Lv(:,:,2) + 0.25 * temp_v2;
    
    % Map Horizontal Sub-Grid
    Lv(:,:,2) = Lv(:,:,2) + v_lr(:,:,2);
    
    % Shift 2x2 blocks forward for v_lr(1)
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

% Constraint Operator C (-L)
function C_v = opC(v, rows, cols)
    C_v = -opL(v, rows, cols);
end

% Adjoint Constraint Operator C* (-L*)
function Cst_y = opCadj(y, rows, cols)
    Cst_y = -opLadj(y, rows, cols);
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
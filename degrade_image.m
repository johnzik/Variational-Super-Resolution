function [low_res_noisy] = degrade_image(image_input, s, noise_variance)
    % DEGRADE_IMAGE Shrinks an image and adds Gaussian noise.
    % Inputs:
    %   image_input    - Path to the image file or an existing image matrix
    %   s              - Factor by which to divide the resolution (e.g., 2, 4)
    %   noise_variance - Variance of the Gaussian noise (e.g., 0.01)
    
    % 1. Load the image if a file path is provided
    if ischar(image_input) || isstring(image_input)
        high_res_img = imread(image_input);
        [~, original_name, ~] = fileparts(image_input);
    else
        high_res_img = image_input;
    end
    
    % 2. Convert to double precision (scales pixel values between 0 and 1)
    % This is required for imnoise to work properly with Gaussian variance
    high_res_img = im2double(high_res_img);
    
    % 3. Shrink the image
    % imresize automatically applies an anti-aliasing filter before shrinking
    % We use 1/s to divide the resolution (e.g., if s=2, scale is 0.5)
    low_res_img = imresize(high_res_img, 1/s);
    
    % 4. Add Gaussian noise
    % Syntax: imnoise(I, 'gaussian', mean, variance)
    % We leave the mean at 0 to keep the overall brightness the same
    low_res_noisy = imnoise(low_res_img, 'gaussian', 0, noise_variance);
    
    % 5. Display the comparison visually
    figure;
    subplot(1,2,1);
    imshow(high_res_img);
    title('Ground Truth (High-Res)');
    
    subplot(1,2,2);
    imshow(low_res_noisy);
    title(['Degraded (Low-Res, s=', num2str(s), ')']);
    
    %6. Save the degraded image
    new_filename = sprintf('degraded_%s_s%d_var%g.png', original_name, s, noise_variance);
    full_save_path = fullfile('./results/degraded/', new_filename);
    imwrite(low_res_noisy, full_save_path);
end
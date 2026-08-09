function [low_res_noisy] = degrade_image_v2(image_input, s, noise_variance)
    % DEGRADE_IMAGE Shrinks an image and adds Gaussian noise.
    % Inputs:
    %   image_input    - Path to the image file or an existing image matrix
    %   s              - Factor by which to divide the resolution (e.g., 2, 4)
    %   noise_variance - Variance of the Gaussian noise (e.g., 0.01)
    
    % 1. Load the image if a file path is provided
    if ischar(image_input) || isstring(image_input)
        high_res_img = imread(image_input);
    else
        high_res_img = image_input;
    end
    
    % 2. Convert to double precision
    high_res_img = im2double(high_res_img);
    
    % 3. Shrink the image 
    % average s x s blocks of pixels (matches opA)
    [h, w, channels] = size(high_res_img);
    low_res_img = zeros(h/s, w/s, channels);
    
    for c = 1:channels
        % Extract single color channel
        channel = high_res_img(:,:,c);
        
        % Reshape the matrix into s x s blocks and calculate the mean
        blocks = reshape(channel, s, h/s, s, w/s);
        low_res_img(:,:,c) = squeeze(mean(mean(blocks, 1), 3));
    end
    
    % 4. Add Gaussian noise
    low_res_noisy = imnoise(low_res_img, 'gaussian', 0, noise_variance);
    
    % 5. Display the comparison visually
    figure;
    subplot(1,2,1);
    imshow(high_res_img);
    title('Ground Truth (High Res)');
    subplot(1,2,2);
    imshow(low_res_noisy);
    title('Degraded Input (Low Res + Noise)');
end
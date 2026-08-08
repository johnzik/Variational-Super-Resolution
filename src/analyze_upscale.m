function analyze_upscale(base_img_path, upscaled_img_path)
    % 1. Load the images
    base_img = imread(base_img_path);
    upscaled_img = imread(upscaled_img_path);
    
    % 2. Convert to double for accurate math calculations
    base_img = im2double(base_img);
    upscaled_img = im2double(upscaled_img);
    
    % 3. Calculate Algorithms (Metrics)
    % Calculate PSNR (Higher is better, usually measured in Decibels / dB)
    psnr_score = psnr(upscaled_img, base_img);
    
    % Calculate SSIM (Closer to 1.0 is better)
    ssim_score = ssim(upscaled_img, base_img);
    
    % Print the results to the command window
    fprintf('--- Quality Analysis ---\n');
    fprintf('PSNR Score: %.2f dB (Higher is better)\n', psnr_score);
    fprintf('SSIM Score: %.4f (Closer to 1.0 is better)\n', ssim_score);
    
    % 4. Create a Visual Error Map
    % imabsdiff finds the absolute difference between the two images
    error_map = imabsdiff(base_img, upscaled_img);
    
    % Multiply by a factor (e.g., 5) to make the faint errors highly visible
    boosted_error_map = error_map * 5; 
    
    % 5. Display the comparison
    figure('Name', 'Image Analysis Comparison', 'Position', [100, 100, 1200, 400]);
    
    subplot(1,3,1);
    imshow(base_img);
    title('Ground Truth (Base)');
    
    subplot(1,3,2);
    imshow(upscaled_img);
    title(['Upscaled (SSIM: ', num2str(ssim_score, '%.3f'), ')']);
    
    subplot(1,3,3);
    imshow(boosted_error_map);
    title('Error Map (Dark = Match, Bright = Error)');
end
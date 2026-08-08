function analyze_upscale_v2(base_img_path, upscaled_img_path)
    % 1. Load the images
    base_img = imread(base_img_path);
    upscaled_img = imread(upscaled_img_path);
    
    % 2. Convert to double for PSNR/SSIM math
    base_double = im2double(base_img);
    upscaled_double = im2double(upscaled_img);
    
    % 3. Calculate Traditional Distortion Metrics (Higher = Better)
    psnr_score = psnr(upscaled_double, base_double);
    ssim_score = ssim(upscaled_double, base_double);
    
    % 4. Calculate Perceptual Metric (Lower = Better, Penalizes Blur)
    % We pass the original uint8 image to PIQE for best results
    piqe_score = piqe(upscaled_img);
    
    % Print the results to the command window
    fprintf('--- Quality Analysis ---\n');
    fprintf('TRADITIONAL (Favors smooth/safe images):\n');
    fprintf('  PSNR Score: %.2f dB (Higher is better)\n', psnr_score);
    fprintf('  SSIM Score: %.4f (Closer to 1.0 is better)\n\n', ssim_score);
    
    fprintf('PERCEPTUAL (Favors sharp/natural images):\n');
    fprintf('  PIQE Score: %.2f (LOWER is better)\n', piqe_score);
    fprintf('------------------------\n\n');
    
    % 5. Display the comparison visually
    figure('Name', 'Image Quality Analysis', 'Position', [150, 150, 900, 450]);
    
    subplot(1,2,1);
    imshow(base_img);
    title('Ground Truth (Base)');
    
    subplot(1,2,2);
    imshow(upscaled_img);
    title(sprintf('Upscaled\nPSNR: %.2f | PIQE: %.2f', psnr_score, piqe_score));
end
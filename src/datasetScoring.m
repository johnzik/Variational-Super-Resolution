function datasetScoring(original_images, upscaled_images)
    % datasetScoringValidation: Tests a set of images for PSNR, SSIM and PIQE.
    % Inputs:
    %   original_images    - A set of string paths to the original images
    %   upscaled_images    - A set of string paths to the upscaled images

    fprintf('Running Dataset Scoring...\n\n');
    
    % Get the size of the dataset
    orgN = length(original_images);
    upscldN = length(upscaled_images);

    if (orgN ~= upscldN)
        error('Original Images Dataset is NOT the same size as Upscaled Images Dataset');
    end

    % Preallocate cell arrays for base and upscaled images 
    base_imgs = cell(orgN, 1);       
    upscld_imgs = cell(orgN, 1);    
    double_base_imgs = cell(orgN, 1);
    double_upscld_imgs = cell(orgN, 1);
    
    % Preallocate scoring matrices
    psnr_scores = zeros(1,orgN);
    ssim_scores = zeros(1,orgN);
    piqe_scores = zeros(1,orgN);
    
    % Preallocate space for storing the images names
    original_names = cell(orgN, 1);
    upscld_names = cell(orgN, 1);
        
    for i = 1:orgN
        % Read images
        base_imgs{i,1} = imread(original_images(i));
        upscld_imgs{i,1} = imread(upscaled_images(i));
        
        % Read images names
        [~, original_names{i,1}, ~] = fileparts(original_images(i));
        [~, upscld_names{i,1}, ~] = fileparts(upscaled_images(i));
        
        % Convert images to doubles 
        double_base_imgs{i,1} = im2double(base_imgs{i,1});
        double_upscld_imgs{i,1} = im2double(upscld_imgs{i,1});
        
        % Calculate the PSNR, SSIM and PIQE scores
        psnr_scores(i) = psnr(double_upscld_imgs{i,1}, double_base_imgs{i,1});
        ssim_scores(i) = ssim(double_upscld_imgs{i,1}, double_base_imgs{i,1});
        piqe_scores(i) = piqe(double_upscld_imgs{i,1});
    end
    
    % Create and display the results table
    resultsTable = table(string(upscld_names), psnr_scores', ssim_scores', piqe_scores', ...
        'VariableNames', {'Upscaled_Image', 'PSNR', 'SSIM', 'PIQE'});
    
    fprintf('--- Quality Analysis ---\n\n');
    fprintf('PSNR: Higher is better\n'); 
    fprintf('SSIM: Closer to 1.0 is better\n');
    fprintf('PIQE: Lower is better\n');
    disp(resultsTable);
end
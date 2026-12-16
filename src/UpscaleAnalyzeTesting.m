clc;
clear;

% analyze_upscale('../datasets/castle.jpg', './results/Results_VarSuperRes_ChambollePock/upscaledChambollePock_castle_s2x_iter41_lamda0.025_20260801_181412.png');
% analyze_upscale('../datasets/castle.jpg', './results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter20_lamda0.05_20260801_185148.png');
% analyze_upscale('../datasets/castle.jpg', './results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter30_lamda0.15_20260801_181942.png');
% analyze_upscale('../datasets/castle.jpg', './results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter10_lamda0.15_20260801_182107.png');

% analyze_upscale_v2('../datasets/castle.jpg', '../results/Results_VarSuperRes_ChambollePock/upscaledChambollePock_castle_s2x_iter41_lamda0.025_20260801_181412.png');
% analyze_upscale_v2('../datasets/castle.jpg', '../results/Results_VarSuperRes_ChambollePock/upscaledChambollePock_castle_s2x_iter97_lamda0.025_var0.01_20260808_170749.png');
% analyze_upscale_v2('../datasets/castle.jpg', '../results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter20_lamda0.05_20260801_185148.png');
% analyze_upscale_v2('../datasets/castle.jpg', '../results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter30_lamda0.15_20260801_181942.png');

original_images_paths = [
                         "../datasets/smallerDiv2k/89.jpg";
                         "../datasets/smallerDiv2k/89.jpg";
                         "../datasets/smallerDiv2k/276.jpg";
                         "../datasets/smallerDiv2k/276.jpg";
                         "../datasets/smallerDiv2k/94.jpg";
                         "../datasets/smallerDiv2k/94.jpg";
                         "../datasets/smallerDiv2k/156.jpg";
                         "../datasets/smallerDiv2k/156.jpg";
                         "../datasets/smallerDiv2k/156.jpg";
                         "../datasets/smallerDiv2k/156.jpg";
                         "../datasets/smallerDiv2k/284.jpg";
                         "../datasets/smallerDiv2k/284.jpg"
                         "../datasets/smallerDiv2k/89.jpg";
                         "../datasets/smallerDiv2k/89.jpg";
                         "../datasets/smallerDiv2k/89.jpg";
                         "../datasets/smallerDiv2k/89.jpg"
                         ];

upscld_images_paths = [
                       "../results/Results_VarSuperRes_ChambollePock/89/upscaledChambollePock_castle_s2x_iter41_lamda0.025_20260801_181412.png";
                       "../results/Results_VarSuperRes_ChambollePock/89/upscaledChambollePock_castle_s2x_iter97_lamda0.025_var0.01_20260808_170749.png";
                       "../results/Results_VarSuperRes_ChambollePock/276/upscaledChambollePock_276_s2x_iter30_lamda0.025_var0.01_20260808_213542.png";
                       "../results/Results_VarSuperRes_ChambollePock/276/upscaledChambollePock_276_s2x_iter60_lamda0.025_var0.01_20260808_213409.png";
                       "../results/Results_VarSuperRes_ChambollePock/94/upscaledChambollePock_94_s2x_iter50_lamda0.05_var0.02_20260809_035144.png";
                       "../results/Results_VarSuperRes_ChambollePock/94/upscaledChambollePock_94_s2x_iter50_lamda0.025_var0.02_20260809_035004.png";
                       "../results/Results_VarSuperRes_ChambollePock/156/upscaledChambollePock_156_s2x_iter50_lamda0.025_var0.01_20260809_035658.png";
                       "../results/Results_VarSuperRes_ChambollePock/156/upscaledChambollePock_156_s2x_iter100_lamda0.025_var0.01_20260809_035954.png";
                       "../results/Results_VarSuperRes_ChambollePock/156/upscaledChambollePock_156_s2x_iter100_lamda0.025_var0.02_20260809_040242.png";
                       "../results/Results_VarSuperRes_ChambollePock/156/upscaledChambollePock_156_s2x_iter100_lamda0.05_var0.02_20260809_040514.png";
                       "../results/Results_VarSuperRes_ChambollePock/284/upscaledChambollePock_284_s2x_iter100_lamda0.01_var0.01_20260812_115313.png";
                       "../results/Results_VarSuperRes_ChambollePock/284/upscaledChambollePock_284_s2x_iter100_lamda0.025_var0.01_20260810_015017.png"
                       "../results/Results_VarSuperRes_ChambollePock/89/upscaledChambollePock_89_s2x_iter16_lamda0.025_var0.01_20261102_160946.png";
                       "../results/Results_VarSuperRes_CondatSplitADMM/89/upscaledCondatADMM_89_s2x_iter32_lamda0.025_20261102_155834.png";
                       "../results/Results_VarSuperRes_ChambollePock/89/upscaledChambollePock_89_s2x_iter31_lamda0.025_var0.01_20261102_162227.png";
                       "../results/Results_VarSuperRes_ChambollePock/89/upscaledChambollePock_89_s2x_iter75_lamda0.02_var0.01_20261102_163852.png"
                       ];

datasetScoring(original_images_paths, upscld_images_paths);
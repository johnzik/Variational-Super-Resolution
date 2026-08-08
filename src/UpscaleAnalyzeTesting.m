clc;
clear;

% analyze_upscale('../datasets/castle.jpg', './results/Results_VarSuperRes_ChambollePock/upscaledChambollePock_castle_s2x_iter41_lamda0.025_20260801_181412.png');
% analyze_upscale('../datasets/castle.jpg', './results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter20_lamda0.05_20260801_185148.png');
% analyze_upscale('../datasets/castle.jpg', './results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter30_lamda0.15_20260801_181942.png');
% analyze_upscale('../datasets/castle.jpg', './results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter10_lamda0.15_20260801_182107.png');

analyze_upscale_v2('../datasets/castle.jpg', '../results/Results_VarSuperRes_ChambollePock/upscaledChambollePock_castle_s2x_iter41_lamda0.025_20260801_181412.png');
analyze_upscale_v2('../datasets/castle.jpg', '../results/Results_VarSuperRes_ChambollePock/upscaledChambollePock_castle_s2x_iter60_lamda0.025_20260802_020735.png');
analyze_upscale_v2('../datasets/castle.jpg', '../results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter20_lamda0.05_20260801_185148.png');
analyze_upscale_v2('../datasets/castle.jpg', '../results/Results_VarSuperRes_CondatSplitADMM/upscaledCondatADMM_castle_s2x_iter30_lamda0.15_20260801_181942.png');

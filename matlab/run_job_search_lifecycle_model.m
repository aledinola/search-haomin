%% Job-search life-cycle model with VFI Toolkit
% Implements documentation/model.tex.

%% 1. Preliminaries
clear;
clc;
close all;

thisFolder = fileparts(mfilename('fullpath'));
toolkitPath = fullfile(thisFolder,'..','..','VFIToolkit-matlab');

addpath(genpath(toolkitPath));
addpath(thisFolder);

%% 2. Parameters, grids, options, and transition probabilities
Params = struct();
vfoptions = struct();
simoptions = struct();

% Demographics
Params.J = 45;
Params.Jr = 31;
Params.agej = 1:Params.J;
N_j = Params.J;

% Preferences
Params.beta = 0.96;
Params.gamma = 2.0;
Params.kappa0 = 0.08;
Params.kappa1 = 1.5;

% Prices and transfers
Params.r = 0.03;
Params.w = 1.0;
Params.mu_n = 0.40;
Params.w_r = 0.45;

% Employment transition parameters
Params.lambda_bar = 0.45;
Params.delta = 0.05;

% Numerical parameters
Params.n_a = 151;
Params.a_max = 20;
Params.initial_employment_prob = 0.80;

s_grid = [0;0.4;0.8;1.2;1.6;2.0];
n_d = numel(s_grid);
d_grid = s_grid;

n_a = Params.n_a;
a_grid = Params.a_max*(linspace(0,1,n_a)'.^3);

% No standard exogenous Markov state in the baseline model.
n_z = 0;
z_grid = [];
pi_z = [];

% Semi-exogenous state: ell=0 non-employed, ell=1 employed.
n_ell = 2;
n_semiz = n_ell;
ell_grid = [0;1];
pi_semiz = build_job_search_pi_semiz(n_ell,s_grid,Params.lambda_bar,Params.delta);

if ~isequal(size(pi_semiz),[n_ell,n_ell,n_d])
    error('pi_semiz has the wrong size.')
end
if any(pi_semiz(:)<0)
    error('pi_semiz contains negative probabilities.')
end
if max(abs(sum(pi_semiz,2)-1),[],'all') >= 1e-12
    error('Rows of pi_semiz must sum to one.')
end

vfoptions.n_semiz = n_semiz;
vfoptions.semiz_grid = ell_grid;
vfoptions.l_dsemiz = 1;
vfoptions.pi_semiz = pi_semiz;
vfoptions.verbose = 1;
vfoptions.divideandconquer = 0;
vfoptions.gridinterplayer = 0;

simoptions.n_semiz = vfoptions.n_semiz;
simoptions.semiz_grid = vfoptions.semiz_grid;
simoptions.l_dsemiz = vfoptions.l_dsemiz;
simoptions.pi_semiz = pi_semiz;
simoptions.d_grid = d_grid;
simoptions.gridinterplayer = vfoptions.gridinterplayer;
simoptions.npoints = 50;
simoptions.nquantiles = 10;
simoptions.whichstats = [1,1,1,0,0,0,0];

DiscountFactorParamNames = {'beta'};

ReturnFn = @(s,aprime,a,ell,agej,Jr,r,w,mu_n,w_r,gamma,kappa0,kappa1) ...
    f_return_fn(s,aprime,a,ell,agej,Jr,r,w,mu_n,w_r,gamma,kappa0,kappa1);

%% 3. Value function iteration for finite horizon
disp('Solving value function and policy function with VFI Toolkit...')
t_start = tic;
[V,Policy] = ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,pi_z,ReturnFn,Params,DiscountFactorParamNames,[],vfoptions);
solve_time = toc(t_start);
fprintf('Value function iteration completed in %6.2f seconds.\n',solve_time);

%% 4. Distribution for finite horizon
jequaloneDist = zeros(n_a,n_semiz,'gpuArray');
jequaloneDist(1,1) = 1 - Params.initial_employment_prob;
jequaloneDist(1,n_ell) = Params.initial_employment_prob;

Params.mewj = ones(1,N_j);
Params.mewj = Params.mewj./sum(Params.mewj);
AgeWeightsParamNames = {'mewj'};

disp('Computing finite-horizon distribution...')
StationaryDist = StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);

%% 5. Calculation of model moments
FnsToEvaluate = struct();
FnsToEvaluate.assets = @(s,aprime,a,ell) a;
FnsToEvaluate.search = @(s,aprime,a,ell) s;
FnsToEvaluate.employment = @(s,aprime,a,ell) (ell==1);

profileOptions = simoptions;
profileOptions.agegroupings = 1:1:N_j;
profileOptions.conditionalrestrictions.NonEmployed = @(s,aprime,a,ell) (ell==0);
profileOptions.conditionalrestrictions.Employed = @(s,aprime,a,ell) (ell==1);
profileOptions.conditionalrestrictions.NonEmployedWorkingAge = @(s,aprime,a,ell,agej,Jr) ((ell==0).*(agej<Jr));

disp('Computing age profiles with VFI Toolkit...')
AgeConditionalStats = LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,profileOptions);

disp('Computing aggregate statistics with VFI Toolkit...')
AllStats = EvalFnOnAgentDist_AllStats_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,profileOptions);

PolicyVals = PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,simoptions);

Results = pack_job_search_results(V,Policy,PolicyVals,StationaryDist,AgeConditionalStats,AllStats,Params,a_grid,s_grid,pi_semiz,solve_time);

outputFolder = fullfile(thisFolder,'output');
if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end
save(fullfile(outputFolder,'job_search_model_results.mat'),'Results');

momentTable = table( ...
    Params.agej(:), ...
    Results.Moments.avg_assets_by_age(:), ...
    Results.Moments.avg_assets_by_age_employment(:,1), ...
    Results.Moments.avg_assets_by_age_employment(:,2), ...
    Results.Moments.avg_search_by_age_non_employed(:), ...
    Results.Moments.avg_employment_by_age(:), ...
    'VariableNames',{'agej','avg_assets','avg_assets_non_employed','avg_assets_employed','avg_search_non_employed','avg_employment'});

disp('Requested model moments:')
disp(momentTable)
fprintf('Saved results to %s\n',fullfile(outputFolder,'job_search_model_results.mat'));

age_grid = Params.agej(:);

figure;
plot(age_grid,Results.Moments.avg_assets_by_age,'LineWidth',1.5)
xlabel('Age')
ylabel('Assets')
title('Average Assets by Age')
grid on

figure;
plot(age_grid,Results.Moments.avg_assets_by_age_employment(:,1),'LineWidth',1.5)
hold on
plot(age_grid,Results.Moments.avg_assets_by_age_employment(:,2),'LineWidth',1.5)
hold off
xlabel('Age')
ylabel('Assets')
title('Average Assets by Age and Employment Status')
legend('Non-employed','Employed','Location','best')
grid on

figure;
plot(age_grid,Results.Moments.avg_search_by_age_non_employed,'LineWidth',1.5)
xlabel('Age')
ylabel('Search effort')
title('Average Search Effort by Age, Non-employed Working-age Agents')
grid on

figure;
plot(age_grid,Results.Moments.avg_employment_by_age,'LineWidth',1.5)
xlabel('Age')
ylabel('Employment rate')
title('Average Employment by Age')
ylim([0,1])
grid on
